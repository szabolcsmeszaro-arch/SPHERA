"""Fused CUDA kernels for one MUSCL-Hancock + HLLC step of ``hydro.Hydro3D`` (GPU, closed bottom).

The array version of Hydro3D.step launches several hundred small CuPy kernels (plus ~100 more for the
Newton iterations of the ghost cells); at 64^3 the GPU mostly waits for the launches. Here a step is 5 kernels:

  hyd_prim     conserved -> primitive variables (rho, v, e), every cell
  hyd_ghost    top and closed-bottom ghost cells in discrete hydrostatic equilibrium (one thread per column,
               Newton iterations on the tabulated EOS)
  hyd_eos      P and c_s^2 from the EOS table, every cell
  hyd_predict  van Leer slopes in x, y, z (hydrostatic-deviation pressure slope in z) and the half-step predictor
  hyd_update   HLLC fluxes through the 6 faces of every interior cell, conservative update, gravity, Q_rad

Expressions and their order follow hydro.py, so the result agrees with the array version to rounding.
The radial-mode damping and the bottom heating layer stay array code (a handful of operations).
The open bottom boundary (experimental) is not fused: Hydro3D uses its array version for it."""

import numpy as np

_SRC = r"""
#define NG 2

#define EOS_ARGS const double* tlP, const double* tG, double ex0, double edxi, double ey0, double edyi, double e_off, int nxe, int nye
#define EOS_PASS tlP, tG, ex0, edxi, ey0, edyi, e_off, nxe, nye

__device__ __forceinline__ void eos_pg(double rho, double e, EOS_ARGS, double* P, double* G)
{
    double x = (log10(fmax(rho, 1.0e-300)) - ex0) * edxi;
    double y = (log10(fmax(e + e_off, 1.0)) - ey0) * edyi;
    x = fmin(fmax(x, 0.0), nxe - 1.000001);
    y = fmin(fmax(y, 0.0), nye - 1.000001);
    int ii = (int)x, jj = (int)y;
    double fx = x - ii, fy = y - jj;
    long long a = (long long)ii * nye + jj, b = a + nye;
    double w00 = (1.0 - fx) * (1.0 - fy), w01 = (1.0 - fx) * fy, w10 = fx * (1.0 - fy), w11 = fx * fy;
    *P = pow(10.0, w00 * tlP[a] + w01 * tlP[a + 1] + w10 * tlP[b] + w11 * tlP[b + 1]);
    if (G) *G = w00 * tG[a] + w01 * tG[a + 1] + w10 * tG[b] + w11 * tG[b + 1];
}

// pressure on the closed bottom wall below a cell with face state (p, r, u = v_z, c) (hydro.wall_pressure)
__device__ __forceinline__ double wall_pressure(double p, double r, double u, double c)
{
    double ps = p - r * c * u + ((u < 0.0) ? r * u * u : 0.0);
    return fmax(ps, 0.1 * p);
}

__device__ double hse_rho(double A, double B, double e, double r, EOS_ARGS)
{
    for (int it = 0; it < 6; ++it) {
        double P0, P1;
        eos_pg(r, e, EOS_PASS, &P0, 0);
        eos_pg(r * 1.001, e, EOS_PASS, &P1, 0);
        double dPdr = (P1 - P0) / (0.001 * r);
        double f = P0 - A - B * r;
        double den = dPdr - B;
        double dr = -f / ((fabs(den) > 1e-300) ? den : 1e-300);
        r = r * fmin(fmax(1.0 + dr / r, 0.5), 2.0);
    }
    return r;
}

// np.interp for one value (xs increasing; clamped at the ends)
__device__ double interp1(double x, const double* xs, const double* fs, int n)
{
    if (x <= xs[0]) return fs[0];
    if (x >= xs[n - 1]) return fs[n - 1];
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) { int mid = (lo + hi) / 2; if (xs[mid] <= x) lo = mid; else hi = mid; }
    return fs[lo] + (fs[lo + 1] - fs[lo]) * (x - xs[lo]) / (xs[lo + 1] - xs[lo]);
}

// density (and e) on the inflow adiabat with P(rho, e_ad(rho)) = Pw: Newton's method in log10 rho from r0
// (Hydro3D._adiabat_rho, same operations)
__device__ double adiabat_rho(double Pw, double r0, const double* adl, const double* ade, int nad, double* e_out,
                              EOS_ARGS)
{
    double lr = fmin(fmax(log10(r0), adl[0]), adl[nad - 1]), lPw = log(Pw), h = 1.0e-3;   // within the adiabat
    for (int it = 0; it < 6; ++it) {
        double e0 = interp1(lr, adl, ade, nad), e1 = interp1(lr + h, adl, ade, nad), P0, P1;
        eos_pg(pow(10.0, lr), e0, EOS_PASS, &P0, 0);
        eos_pg(pow(10.0, lr + h), e1, EOS_PASS, &P1, 0);
        double d = (log(P1) - log(P0)) / h;
        if (!(d > 0.1)) d = 2.3;
        lr = fmin(fmax(lr + fmin(fmax(-(log(P0) - lPw) / d, -0.3), 0.3), adl[0]), adl[nad - 1]);
    }
    *e_out = interp1(lr, adl, ade, nad);
    return pow(10.0, lr);
}

// open bottom (Hydro3D.open_bottom_ghosts), pass 1, one thread per column: the column's continued mass flux MF
// (the bottom cell's rho v_z, x damp for inflows)
extern "C" __global__ void hyd_open_flux(const double* R, const double* VZ, double* MF, double damp, int nx, int ny)
{
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)nx * ny;
    if (c >= pl) return;
    long long ib = (long long)NG * pl + c;
    double vb = VZ[ib];
    MF[c] = R[ib] * vb * (vb > 0.0 ? damp : 1.0);
}

// (rho, e) at the pressure Pw of gas (r0, e0, p0) compressed at constant entropy (hydro._isentropic_rho)
__device__ double isentropic_rho(double Pw, double r0, double e0, double p0, double g1, double* eg, EOS_ARGS)
{
    double q = 1.0 / fmin(fmax(g1, 1.05), 2.0);
    double a = p0 / r0;
    double r = r0 * pow(Pw / p0, q);
    for (int it = 0; it < 8; ++it) {
        double e = e0 + 0.5 * (a + Pw / r) * log(r / r0), p;
        eos_pg(r, e, EOS_PASS, &p, 0);
        r = r * pow(Pw / p, q);
    }
    *eg = e0 + 0.5 * (a + Pw / r) * log(r / r0);
    return r;
}

// density, e (*eg) and pressure (*p0) with P = A + B rho of gas (r0, e0, *p0) compressed at constant entropy
// (hydro._isentropic_hse)
__device__ double isentropic_hse(double A, double B, double r0, double e0, double* p0, double g1, double* eg, EOS_ARGS)
{
    double gm = fmin(fmax(g1, 1.05), 2.0);
    double a = *p0 / r0, r = r0 * pow(A / *p0, 1.0 / gm), Pw;
    for (int it = 0; it < 8; ++it) {
        Pw = A + B * r;
        double e = e0 + 0.5 * (a + Pw / r) * log(r / r0), p;
        eos_pg(r, e, EOS_PASS, &p, 0);
        r = r * pow(Pw / p, 1.0 / fmax(gm - B * r / Pw, 0.5));
    }
    Pw = A + B * r;
    *eg = e0 + 0.5 * (a + Pw / r) * log(r / r0);
    *p0 = Pw;
    return r;
}

// open bottom, pass 2 (after the layer sums of MF: sums[0] = sum of the positive MF, sums[1] = minus the sum of the
// negative), one thread per column: the ghost mass flux mg = MF x the scale of its direction (both directions
// scaled to the smaller total: zero net flux, no column changes direction, nothing amplified; hydro.open_flux_scale),
// and the ghost layers: total pressure P + mg^2 / rho_g = P_bot (2 passes), inflows on the adiabat and at rest
// horizontally, outflows on the bottom cell's own adiabat with its v_x, v_y; v_z = mg / rho_g
extern "C" __global__ void hyd_open_bottom(double* R, double* VX, double* VY, double* VZ, double* EE, const double* MF,
                                           const double* sums, const double* Pbot, const double* ein,
                                           const double* adl, const double* ade, int nad, int nx, int ny, EOS_ARGS)
{
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)nx * ny;
    if (c >= pl) return;
    long long ib = (long long)NG * pl + c;
    double rb = R[ib], vb = VZ[ib], eb = EE[ib];
    bool inflow = vb > 0.0;
    double mp = sums[0], mn = sums[1];
    bool ok = (mp > 0.0) && (mn > 0.0);
    double mt = fmin(mp, mn);
    double f = MF[c] > 0.0 ? (ok ? mt / mp : 0.0) : (ok ? mt / mn : 0.0);
    double mg = MF[c] * f;
    double pb, g1b;
    eos_pg(rb, eb, EOS_PASS, &pb, &g1b);
    double ro = rb, eo = eb, po = pb, Pw = pb;           // outflow state one level up (its adiabat is followed down)
    for (int m = 1; m <= NG; ++m) {
        long long i = (long long)(NG - m) * pl + c;
        double Pb = Pbot[NG - m];
        double eg = eb, rg = rb;
        for (int pass = 0; pass < 2; ++pass) {
            Pw = fmax(Pb - mg * mg / rg, 0.5 * Pb);
            if (!inflow) rg = isentropic_rho(Pw, ro, eo, po, g1b, &eg, EOS_PASS);
            else if (nad > 0) rg = adiabat_rho(Pw, rg, adl, ade, nad, &eg, EOS_PASS);
            else { eg = ein[NG - m]; rg = hse_rho(Pw, 0.0, eg, rg, EOS_PASS); }
        }
        ro = rg; eo = eg; po = Pw;
        R[i] = rg; EE[i] = eg;
        VX[i] = inflow ? 0.0 : VX[ib];
        VY[i] = inflow ? 0.0 : VY[ib];
        VZ[i] = mg / rg;
    }
}

__device__ __forceinline__ double vanleer(double a, double b)
{
    return (a * b > 0.0) ? (2.0 * a * b / (a + b + 1.0e-300)) : 0.0;
}

// conserved -> primitive (every cell incl. ghosts; ghosts are overwritten by hyd_ghost)
extern "C" __global__ void hyd_prim(const double* rho, const double* mx, const double* my, const double* mz,
                                    const double* E, double* R, double* VX, double* VY, double* VZ, double* EE,
                                    double e_floor, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double r = fmax(rho[i], 1.0e-30);
    double vx = mx[i] / r, vy = my[i] / r, vz = mz[i] / r;
    R[i] = r; VX[i] = vx; VY[i] = vy; VZ[i] = vz;
    EE[i] = fmax(E[i] / r - 0.5 * (vx * vx + vy * vy + vz * vz), e_floor);
}

// ghost cells: top (HSE at the top cell's e, velocities copied; v_z mirrored where the top cell flows in), bottom closed wall (HSE, mirrored v_z)
extern "C" __global__ void hyd_ghost(double* R, double* VX, double* VY, double* VZ, double* EE,
                                     const double* g, const double* dz, int nz, int nx, int ny, EOS_ARGS)
{
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)nx * ny;
    if (c >= pl) return;
    int kt = NG + nz - 1;
    long long it = (long long)kt * pl + c;
    bool inflow = VZ[it] < 0.0;          // open for outflows, closed (mirrored v_z) for inflows
    for (int m = 1; m <= NG; ++m) {
        int k = kt + m;
        long long i = (long long)k * pl + c, im = (long long)(k - 1) * pl + c, imr = (long long)(kt - m + 1) * pl + c;
        double Pm;
        eos_pg(R[im], EE[im], EOS_PASS, &Pm, 0);
        double hm = 0.5 * R[im] * g[k - 1] * dz[k - 1];
        // cells of ~2 local H_p or more: the additive HSE has no positive root -> isothermal exponential (hydro.THICK_CELL)
        bool thick = hm > 0.95 * Pm;
        double A = thick ? Pm * exp(-(hm / Pm) * (1.0 + dz[k] / dz[k - 1])) : Pm - hm;
        R[i] = hse_rho(A, thick ? 0.0 : -0.5 * g[k] * dz[k], EE[it], R[im] * 0.8, EOS_PASS);
        EE[i] = EE[it];
        VX[i] = VX[it]; VY[i] = VY[it]; VZ[i] = inflow ? -VZ[imr] : VZ[it];
    }
    int kb = NG;
    double Pp, g1b;
    eos_pg(R[(long long)kb * pl + c], EE[(long long)kb * pl + c], EOS_PASS, &Pp, &g1b);
    for (int m = 1; m <= NG; ++m) {
        int k = kb - m, km = kb + m - 1;
        long long i = (long long)k * pl + c, ip = (long long)(k + 1) * pl + c, imr = (long long)km * pl + c;
        double A = Pp + 0.5 * R[ip] * g[k + 1] * dz[k + 1], eg;
        R[i] = isentropic_hse(A, 0.5 * g[k] * dz[k], R[ip], EE[ip], &Pp, g1b, &eg, EOS_PASS);
        EE[i] = eg;
        VX[i] = VX[imr]; VY[i] = VY[imr]; VZ[i] = -VZ[imr];
    }
}

extern "C" __global__ void hyd_eos(const double* R, const double* EE, double* P, double* C2, long long n, EOS_ARGS)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double p, g1;
    eos_pg(R[i], EE[i], EOS_PASS, &p, &g1);
    P[i] = p;
    C2[i] = g1 * p / R[i];
}

// slopes + half-step predictor, every cell (N levels). W order: rho, vx, vy, vz, P, e
extern "C" __global__ void hyd_predict(const double* R, const double* VX, const double* VY, const double* VZ,
                                       const double* P, const double* EE, const double* C2,
                                       const double* g, const double* dz, const double* hz,
                                       double* WH, double* DX, double* DY, double* DZ, double* C,
                                       double dx, double dy, double dt, int N, int nx, int ny)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)nx * ny;
    long long ntot = (long long)N * pl;
    if (i >= ntot) return;
    int j = i % ny;
    int ix = (i / ny) % nx;
    int k = i / pl;
    long long xm = i + (long long)(((ix - 1 + nx) % nx) - ix) * ny, xp = i + (long long)(((ix + 1) % nx) - ix) * ny;
    long long ym = i + (((j - 1 + ny) % ny) - j), yp = i + (((j + 1) % ny) - j);
    const double* W[6] = {R, VX, VY, VZ, P, EE};
    double w[6], sx[6], sy[6], sz[6];
    for (int n = 0; n < 6; ++n) {
        const double* a = W[n];
        double a0 = a[i];
        w[n] = a0;
        sx[n] = vanleer(a0 - a[xm], a[xp] - a0);
        sy[n] = vanleer(a0 - a[ym], a[yp] - a0);
        if (k == 0 || k == N - 1) {
            sz[n] = 0.0;
        } else {
            double dlo = (a0 - a[i - pl]) / hz[k - 1];
            double dhi = (a[i + pl] - a0) / hz[k];
            sz[n] = vanleer(dlo, dhi) * dz[k];
        }
    }
    // hydrostatic-deviation pressure slope in z
    double rg = R[i] * g[k];
    if (k == 0 || k == N - 1) {
        sz[4] = -rg * dz[k];
    } else {
        double rgm = R[i - pl] * g[k - 1], rgp = R[i + pl] * g[k + 1];
        double dev_b = ((P[i] - P[i - pl]) + 0.5 * (rg * dz[k] + rgm * dz[k - 1])) / hz[k - 1];
        double dev_f = ((P[i + pl] - P[i]) + 0.5 * (rgp * dz[k + 1] + rg * dz[k])) / hz[k];
        sz[4] = -rg * dz[k] + vanleer(dev_b, dev_f) * dz[k];
    }
    double r = w[0], ux = w[1], uy = w[2], uz = w[3], p = w[4], ee = w[5], c2 = C2[i];
    double dzk = dz[k];
    double divv = sx[1] / dx + sy[2] / dy + sz[3] / dzk;
    double adv[6];
    for (int n = 0; n < 6; ++n) adv[n] = ux * sx[n] / dx + uy * sy[n] / dy + uz * sz[n] / dzk;
    double h = 0.5 * dt;
    double r_h = r - h * (adv[0] + r * divv);
    double ux_h = ux - h * (adv[1] + sx[4] / (r * dx));
    double uy_h = uy - h * (adv[2] + sy[4] / (r * dy));
    double uz_h = uz - h * (adv[3] + sz[4] / (r * dzk) + g[k]);
    double p_h = p - h * (adv[4] + r * c2 * divv);
    double e_h = ee - h * (adv[5] + (p / r) * divv);
    WH[i] = fmax(r_h, 1e-30);
    WH[ntot + i] = ux_h;
    WH[2 * ntot + i] = uy_h;
    WH[3 * ntot + i] = uz_h;
    WH[4 * ntot + i] = fmax(p_h, 1e-30);
    WH[5 * ntot + i] = e_h;
    for (int n = 0; n < 6; ++n) { DX[n * ntot + i] = sx[n]; DY[n * ntot + i] = sy[n]; DZ[n * ntot + i] = sz[n]; }
    C[i] = c2 * r / p;                       // Gamma_1 (face sound speeds: sqrt(Gamma_1 max(p_f/r_f, p_h/r_h)))
}

__device__ void hllc(double rL, double uL, double aL, double bL, double pL, double EL, double cL,
                     double rR, double uR, double aR, double bR, double pR, double ER, double cR, double* out)
{
    double SL = fmin(uL - cL, uR - cR);
    double SR = fmax(uL + cL, uR + cR);
    double dL = rL * (SL - uL);
    double dR = rR * (SR - uR);
    double den = dL - dR;
    double Ss = (pR - pL + uL * dL - uR * dR) / ((fabs(den) > 1e-300) ? den : 1e-300);
    if (SL >= 0.0) {
        out[0] = rL * uL; out[1] = rL * uL * uL + pL; out[2] = rL * uL * aL; out[3] = rL * uL * bL;
        out[4] = (EL + pL) * uL;
    } else if (Ss >= 0.0) {
        double FL[5] = {rL * uL, rL * uL * uL + pL, rL * uL * aL, rL * uL * bL, (EL + pL) * uL};
        double UL[5] = {rL, rL * uL, rL * aL, rL * bL, EL};
        double f = dL / (SL - Ss);
        double Us[5] = {f, f * Ss, f * aL, f * bL, f * (EL / rL + (Ss - uL) * (Ss + pL / dL))};
        for (int n = 0; n < 5; ++n) out[n] = FL[n] + SL * (Us[n] - UL[n]);
    } else if (SR > 0.0) {
        double FR[5] = {rR * uR, rR * uR * uR + pR, rR * uR * aR, rR * uR * bR, (ER + pR) * uR};
        double UR[5] = {rR, rR * uR, rR * aR, rR * bR, ER};
        double f = dR / (SR - Ss);
        double Us[5] = {f, f * Ss, f * aR, f * bR, f * (ER / rR + (Ss - uR) * (Ss + pR / dR))};
        for (int n = 0; n < 5; ++n) out[n] = FR[n] + SR * (Us[n] - UR[n]);
    } else {
        out[0] = rR * uR; out[1] = rR * uR * uR + pR; out[2] = rR * uR * aR; out[3] = rR * uR * bR;
        out[4] = (ER + pR) * uR;
    }
}

// flux through the face between cell qL (left, +0.5 slope) and qR (right, -0.5 slope) along direction dir
// (0 = x, 1 = y, 2 = z); F in conserved order (rho, mx, my, mz, E)
__device__ void face_flux(const double* WH, const double* D, const double* C, long long qL, long long qR, int dir, long long ntot,
                          double* F)
{
    double WL[6], WR[6];
    for (int n = 0; n < 6; ++n) {
        WL[n] = WH[n * ntot + qL] + 0.5 * D[n * ntot + qL];
        WR[n] = WH[n * ntot + qR] - 0.5 * D[n * ntot + qR];
    }
    // face positivity: density and pressure >= FACE_FLOOR x the cell's half-step value (hydro.FACE_FLOOR)
    WL[0] = fmax(WL[0], 0.1 * WH[qL]); WR[0] = fmax(WR[0], 0.1 * WH[qR]);
    WL[4] = fmax(WL[4], 0.1 * WH[4 * ntot + qL]); WR[4] = fmax(WR[4], 0.1 * WH[4 * ntot + qR]);
    int iu = 1 + dir, ia = (dir == 0) ? 2 : 1, ib = (dir == 2) ? 2 : 3;
    double rL = WL[0], pL = WL[4], eL = WL[5], uL = WL[iu], aL = WL[ia], bL = WL[ib];
    double rR = WR[0], pR = WR[4], eR = WR[5], uR = WR[iu], aR = WR[ia], bR = WR[ib];
    double EL = rL * (eL + 0.5 * (uL * uL + aL * aL + bL * bL));
    double ER = rR * (eR + 0.5 * (uR * uR + aR * aR + bR * bR));
    double out[5];
    // wave speeds with the face states' sound speeds (cell Gamma_1), never below the cell's half-step one
    // (hydro.face_sound_speed; C = Gamma_1)
    double cl = sqrt(C[qL] * fmax(pL / rL, WH[4 * ntot + qL] / WH[qL]));
    double cr = sqrt(C[qR] * fmax(pR / rR, WH[4 * ntot + qR] / WH[qR]));
    hllc(rL, uL, aL, bL, pL, EL, cl, rR, uR, aR, bR, pR, ER, cr, out);
    F[0] = out[0]; F[4] = out[4];
    F[iu] = out[1]; F[ia] = out[2]; F[ib] = out[3];
}

extern "C" __global__ void hyd_update(double* rho, double* mx, double* my, double* mz, double* E,
                                      const double* WH, const double* DX, const double* DY, const double* DZ,
                                      const double* C, const double* g, const double* dz, const double* Q,
                                      double dx, double dy, double dt, int nz, int nx, int ny, int closed_bottom)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)nx * ny;
    if (t >= (long long)nz * pl) return;
    long long ntot = (long long)(nz + 2 * NG) * pl;
    int j = t % ny;
    int ix = (t / ny) % nx;
    int k = t / pl + NG;
    long long i = (long long)k * pl + (long long)ix * ny + j;
    long long xm = i + (long long)(((ix - 1 + nx) % nx) - ix) * ny, xp = i + (long long)(((ix + 1) % nx) - ix) * ny;
    long long ym = i + (((j - 1 + ny) % ny) - j), yp = i + (((j + 1) % ny) - j);
    double Fxp[5], Fxm[5], Fyp[5], Fym[5], Fzp[5], Fzm[5];
    face_flux(WH, DX, C, i, xp, 0, ntot, Fxp);
    face_flux(WH, DX, C, xm, i, 0, ntot, Fxm);
    face_flux(WH, DY, C, i, yp, 1, ntot, Fyp);
    face_flux(WH, DY, C, ym, i, 1, ntot, Fym);
    face_flux(WH, DZ, C, i, i + pl, 2, ntot, Fzp);
    if (closed_bottom && k == NG) {              // wall face: no mass/energy flux, wall pressure only
        Fzm[0] = 0.0; Fzm[1] = 0.0; Fzm[2] = 0.0; Fzm[4] = 0.0;
        double pw = fmax(WH[4 * ntot + i] - 0.5 * DZ[4 * ntot + i], 0.1 * WH[4 * ntot + i]);
        double rw = fmax(WH[i] - 0.5 * DZ[i], 0.1 * WH[i]);
        Fzm[3] = wall_pressure(pw, rw, WH[3 * ntot + i] - 0.5 * DZ[3 * ntot + i],
                               sqrt(C[i] * fmax(pw / rw, WH[4 * ntot + i] / WH[i])));
    } else {
        face_flux(WH, DZ, C, i - pl, i, 2, ntot, Fzm);
    }
    double dzk = dz[k];
    double* U[5] = {rho, mx, my, mz, E};
    for (int n = 0; n < 5; ++n) {
        double dFx = (Fxp[n] - Fxm[n]) / dx;
        double dFy = (Fyp[n] - Fym[n]) / dy;
        double dFz = (Fzp[n] - Fzm[n]) / dzk;
        U[n][i] = U[n][i] - dt * (dFx + dFy + dFz);
    }
    mz[i] = mz[i] - dt * WH[i] * g[k];
    E[i] = E[i] - dt * g[k] * 0.5 * (Fzp[0] + Fzm[0]) + dt * Q[t];
    rho[i] = fmax(rho[i], 1e-30);
}
"""

_MODULE = None


def _module():
    global _MODULE
    if _MODULE is None:
        import cupy as cp

        _MODULE = cp.RawModule(code=_SRC, options=("-std=c++11",))
    return _MODULE


def _launch(kernel, n, args, threads=128):
    kernel(((int(n) + threads - 1) // threads,), (threads,), args)


def open_bottom_setup(fh, hydro, mod):
    """Kernels and constant arguments of the open bottom (hyd_open_bottom / hyd_open_vz) for a fused-hydro object
    fh with buffers R, VX, VY, VZ, EE and eos_args (FusedHydro, gpu_hydro_weno.FusedWeno)."""
    import cupy as cp

    fh.k_obf = mod.get_function("hyd_open_flux")
    fh.k_ob = mod.get_function("hyd_open_bottom")
    fh.MF = cp.empty(hydro.nx * hydro.ny)
    has_ad = hydro.ad_lr is not None
    adl = cp.ascontiguousarray(hydro.ad_lr if has_ad else cp.zeros(1), dtype=cp.float64)
    ade = cp.ascontiguousarray(hydro.ad_e if has_ad else cp.zeros(1), dtype=cp.float64)
    from .hydro import OPEN_INFLOW_DAMP
    fh.ob_args = (cp.asarray(np.asarray(hydro.P_bot, dtype=np.float64)),
                  cp.ascontiguousarray(hydro.e_in, dtype=cp.float64), adl, ade,
                  np.int32(int(adl.size) if has_ad else 0))
    fh.ob_damp = np.float64(OPEN_INFLOW_DAMP)


def open_bottom_launch(fh, hydro):
    """The open-bottom ghost layers on fh's buffers: 2 small kernels + two sums (no host synchronisation)."""
    import cupy as cp

    pl = hydro.nx * hydro.ny
    nxy = (np.int32(hydro.nx), np.int32(hydro.ny))
    _launch(fh.k_obf, pl, (fh.R, fh.VZ, fh.MF, fh.ob_damp) + nxy)
    sums = cp.stack([cp.sum(cp.maximum(fh.MF, 0.0)), -cp.sum(cp.minimum(fh.MF, 0.0))])
    _launch(fh.k_ob, pl, (fh.R, fh.VX, fh.VY, fh.VZ, fh.EE, fh.MF, sums) + fh.ob_args + nxy + fh.eos_args)


class FusedHydro:
    """Buffers and launches for Hydro3D.step on the GPU (closed or open bottom)."""

    def __init__(self, hydro):
        import cupy as cp

        self.h = hydro
        N = hydro.nz + 2 * 2
        shape = (N, hydro.nx, hydro.ny)
        self.N = N
        self.R, self.VX, self.VY, self.VZ, self.EE, self.P, self.C2, self.C = (
            cp.empty(shape) for _ in range(8))
        self.WH = cp.empty((6,) + shape)
        self.DX = cp.empty((6,) + shape)
        self.DY = cp.empty((6,) + shape)
        self.DZ = cp.empty((6,) + shape)
        self.g = cp.asarray(hydro.g_np, dtype=cp.float64)
        self.dz = cp.asarray(hydro.dz_np, dtype=cp.float64)
        self.hz = cp.asarray(0.5 * (hydro.dz_np[1:] + hydro.dz_np[:-1]), dtype=cp.float64)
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
        self.k_pred = mod.get_function("hyd_predict")
        self.k_upd = mod.get_function("hyd_update")
        if hydro.bottom == "open":
            open_bottom_setup(self, hydro, mod)

    def step(self, dt, Q_rad):
        import cupy as cp

        h = self.h
        nx, ny, nz, N = h.nx, h.ny, h.nz, self.N
        ncell = N * nx * ny
        i32, f64 = np.int32, np.float64
        Q = cp.ascontiguousarray(Q_rad, dtype=cp.float64)
        _launch(self.k_prim, ncell, (h.rho, h.mx, h.my, h.mz, h.E, self.R, self.VX, self.VY, self.VZ, self.EE,
                                     f64(h.e_floor), np.int64(ncell)))
        _launch(self.k_ghost, nx * ny, (self.R, self.VX, self.VY, self.VZ, self.EE, self.g, self.dz,
                                        i32(nz), i32(nx), i32(ny)) + self.eos_args)
        if h.bottom == "open":              # open bottom: hyd_open_bottom / hyd_open_vz (= hydro.open_bottom_ghosts)
            open_bottom_launch(self, h)
        _launch(self.k_eos, ncell, (self.R, self.EE, self.P, self.C2, np.int64(ncell)) + self.eos_args)
        _launch(self.k_pred, ncell, (self.R, self.VX, self.VY, self.VZ, self.P, self.EE, self.C2, self.g, self.dz,
                                     self.hz, self.WH, self.DX, self.DY, self.DZ, self.C,
                                     f64(h.dx), f64(h.dy), f64(dt), i32(N), i32(nx), i32(ny)))
        _launch(self.k_upd, nz * nx * ny, (h.rho, h.mx, h.my, h.mz, h.E, self.WH, self.DX, self.DY, self.DZ,
                                           self.C, self.g, self.dz, Q, f64(h.dx), f64(h.dy), f64(dt),
                                           i32(nz), i32(nx), i32(ny), i32(1 if h.bottom == "closed" else 0)))
