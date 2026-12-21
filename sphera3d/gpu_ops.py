"""Fused CuPy kernels for the table lookups and plane shears of the 3D code.

CuPy's advanced indexing (tab[i, j] with two index arrays) costs ~0.4 ms per gather, and a bilinear lookup needs
12 of them; each kernel here does a whole lookup in one launch. The NumPy code paths in eos_table / opacity_bins /
rt are used on the CPU and give the same results (same formulas, FP64)."""

from typing import Any

_KERNELS = {}


def is_cupy(xp: Any) -> bool:
    return getattr(xp, "__name__", "") == "cupy"


def _k(name: str):
    if name in _KERNELS:
        return _KERNELS[name]
    import cupy as cp

    if name == "eos":
        k = cp.ElementwiseKernel(
            "float64 rho, float64 e, raw float64 tT, raw float64 tlP, raw float64 tG, "
            "float64 x0, float64 dxi, float64 y0, float64 dyi, float64 e_off, int32 nx, int32 ny",
            "float64 T, float64 P, float64 G",
            """
            double x = (log10(fmax(rho, 1.0e-300)) - x0) * dxi;
            double y = (log10(fmax(e + e_off, 1.0)) - y0) * dyi;
            x = fmin(fmax(x, 0.0), nx - 1.000001);
            y = fmin(fmax(y, 0.0), ny - 1.000001);
            int ii = (int)x, jj = (int)y;
            double fx = x - ii, fy = y - jj;
            long long a = (long long)ii * ny + jj, b = a + ny;
            double w00 = (1.0 - fx) * (1.0 - fy), w01 = (1.0 - fx) * fy, w10 = fx * (1.0 - fy), w11 = fx * fy;
            T = w00 * tT[a] + w01 * tT[a + 1] + w10 * tT[b] + w11 * tT[b + 1];
            P = pow(10.0, w00 * tlP[a] + w01 * tlP[a + 1] + w10 * tlP[b] + w11 * tlP[b + 1]);
            G = w00 * tG[a] + w01 * tG[a + 1] + w10 * tG[b] + w11 * tG[b + 1];
            """, "sphera3d_eos_lookup")
    elif name == "kappa":
        k = cp.ElementwiseKernel(
            "raw float64 T, raw float64 P, raw float64 tab, float64 x0, float64 dxi, float64 y0, float64 dyi, "
            "int32 nT, int32 nP, int64 npts",
            "float64 kap",
            """
            long long b = i / npts, q = i % npts;
            double x = (log10(T[q]) - x0) * dxi;
            double y = (log10(fmax(P[q], 1.0e-30)) - y0) * dyi;
            x = fmin(fmax(x, 0.0), nT - 1.000001);
            y = fmin(fmax(y, 0.0), nP - 1.000001);
            int ii = (int)x, jj = (int)y;
            double fx = x - ii, fy = y - jj;
            long long a = (b * nT + ii) * (long long)nP + jj, c = a + nP;
            kap = exp((1.0 - fx) * ((1.0 - fy) * tab[a] + fy * tab[a + 1]) + fx * ((1.0 - fy) * tab[c] + fy * tab[c + 1]));
            """, "sphera3d_kappa_lookup")
    elif name == "planck":
        k = cp.ElementwiseKernel(
            "raw float64 T, raw float64 tab, float64 x0, float64 dxi, int32 nTB, int64 npts",
            "float64 B",
            """
            long long b = i / npts, q = i % npts;
            double x = (log10(T[q]) - x0) * dxi;
            x = fmin(fmax(x, 0.0), nTB - 1.000001);
            int ii = (int)x;
            double f = x - ii;
            long long a = b * nTB + ii;
            B = exp((1.0 - f) * tab[a] + f * tab[a + 1]);
            """, "sphera3d_planck_lookup")
    elif name == "radlam":
        # sum_b k_b dB_b/dT per cell (implicit radiative-relaxation rate of run.py), one thread per column (from the
        # top down, accumulating each bin's optical depth above the cell), without (n_bin, cells) temporaries.
        # dB/dT: the slope of the Planck table's interpolant at T, B d ln B / dT (BinnedOpacity.dBdT; a forward
        # difference vanished at and beyond the hot end of the table). k_b: the part of
        # the cell's emission that leaves it, chi esc (esc = (1 - exp(-dtau)) / dtau, dtau = chi_b dz), for cells
        # below the surface (optical depth above tau_a: weight 1 - exp(-tau_a / 0.3)) at most the diffusion rate to
        # the neighbours, (2 / (3 chi)) (1/dx^2 + 1/dy^2 + 1/dz^2) (as the star-in-a-box model, run_global.py)
        k = cp.ElementwiseKernel(
            "raw float64 T, raw float64 chi, raw float64 S, raw float64 dz, raw float64 tab, float64 x0, float64 dxi, "
            "int32 nTB, int32 nb, int64 npts, int64 plane, int32 nz, float64 cxy",
            "raw float64 out",
            """
            double tau[32];
            for (int b = 0; b < nb; ++b) tau[b] = 0.0;
            for (int k = nz - 1; k >= 0; --k) {
                long long q = (long long)k * plane + i;
                double Tq = T[q];
                double x = (log10(Tq) - x0) * dxi;
                x = fmin(fmax(x, 0.0), nTB - 1.000001);
                int ii = (int)x;
                double sl = dxi / (2.302585092994046 * Tq);      // d(table index) / dT
                double dzk = dz[k];
                double cdiff = (2.0 / 3.0) * (cxy + 1.0 / (dzk * dzk));
                double acc = 0.0;
                for (int b = 0; b < nb; ++b) {
                    long long c = (long long)b * npts + q;
                    long long a = (long long)b * nTB + ii;
                    double dBdT = S[c] * (tab[a + 1] - tab[a]) * sl;
                    double ch = chi[c];
                    double dtau = ch * dzk;
                    double esc = (dtau > 1.0e-6) ? (-expm1(-dtau) / fmax(dtau, 1.0e-300)) : 1.0;
                    double kth = ch * esc;
                    double kdf = cdiff / fmax(ch, 1.0e-300);
                    double w = exp(-tau[b] / 0.3);
                    acc += dBdT * (w * kth + (1.0 - w) * fmin(kth, kdf));
                    tau[b] += dtau;
                }
                out[q] = acc;
            }
            """, "sphera3d_radlam_col")
    elif name == "shear":
        # out[m, k, ix, iy] = bilinear periodic sample of a[m, k, :, :] at (ix + sx_k, iy + sy_k)
        k = cp.ElementwiseKernel(
            "raw float64 a, raw int32 ox, raw int32 oy, raw float64 fxk, raw float64 fyk, int32 nz, int32 nx, int32 ny, "
            "int32 kofs",
            "float64 out",
            """
            int iy = i % ny;
            int ix = (i / ny) % nx;
            int kk = (i / ((long long)ny * nx)) % nz;
            long long m = i / ((long long)ny * nx * nz);
            int kp = kk + kofs;
            int x0 = (ix + ox[kp]) % nx; if (x0 < 0) x0 += nx;
            int y0 = (iy + oy[kp]) % ny; if (y0 < 0) y0 += ny;
            int x1 = (x0 + 1) % nx, y1 = (y0 + 1) % ny;
            double fx = fxk[kp], fy = fyk[kp];
            long long base = (m * nz + kk) * (long long)nx * ny;
            out = (1.0 - fx) * ((1.0 - fy) * a[base + (long long)x0 * ny + y0] + fy * a[base + (long long)x0 * ny + y1])
                + fx * ((1.0 - fy) * a[base + (long long)x1 * ny + y0] + fy * a[base + (long long)x1 * ny + y1]);
            """, "sphera3d_shear")
    else:
        raise KeyError(name)
    _KERNELS[name] = k
    return k


def eos_lookup(table, rho, e):
    import cupy as cp

    rho = cp.ascontiguousarray(rho, dtype=cp.float64)
    e = cp.ascontiguousarray(e, dtype=cp.float64)
    lr, le = table.lrho, table.le
    return _k("eos")(rho, e, table.T, table.logP, table.gamma1,
                     float(lr[0]), 1.0 / float(lr[1] - lr[0]), float(le[0]), 1.0 / float(le[1] - le[0]),
                     float(table.e_off), int(len(lr)), int(len(le)))


def kappa_lookup(opa, T, P):
    import cupy as cp

    T = cp.ascontiguousarray(T, dtype=cp.float64)
    P = cp.ascontiguousarray(P, dtype=cp.float64)
    nb = opa.ln_kappa.shape[0]
    out = cp.empty((nb,) + T.shape, dtype=cp.float64)
    _k("kappa")(T, P, opa.ln_kappa, float(opa.lT[0]), 1.0 / float(opa.lT[1] - opa.lT[0]),
                float(opa.lP[0]), 1.0 / float(opa.lP[1] - opa.lP[0]), int(len(opa.lT)), int(len(opa.lP)),
                int(T.size), out)
    return out


def planck_lookup(opa, T):
    import cupy as cp

    T = cp.ascontiguousarray(T, dtype=cp.float64)
    nb = opa.ln_B.shape[0]
    out = cp.empty((nb,) + T.shape, dtype=cp.float64)
    _k("planck")(T, opa.ln_B, float(opa.lT_B[0]), 1.0 / float(opa.lT_B[1] - opa.lT_B[0]), int(len(opa.lT_B)),
                 int(T.size), out)
    return out


def radiative_lambda_sum(opa, chi, S, T, dz, dx, dy):
    """sum_b k_b dB_b/dT per cell (T.shape) in one pass, for the implicit radiative-relaxation factor in run.py:
    k_b = chi_b esc_b near the surface, limited to the diffusion rate (2 / (3 chi_b)) (1/dx^2 + 1/dy^2 + 1/dz^2)
    below it (see the 'radlam' kernel). chi, S: (n_bin, nz, nx, ny); dz: cell heights (nz,); dx, dy: [cm]."""
    import cupy as cp

    T = cp.ascontiguousarray(T, dtype=cp.float64)
    chi = cp.ascontiguousarray(chi, dtype=cp.float64)
    S = cp.ascontiguousarray(S, dtype=cp.float64)
    dz = cp.ascontiguousarray(cp.asarray(dz, dtype=cp.float64).reshape(-1))
    nb = int(chi.shape[0])
    if nb > 32:
        raise ValueError("radiative_lambda_sum: at most 32 opacity bins")
    nz = int(T.shape[0])
    plane = int(T.shape[-1] * T.shape[-2])
    out = cp.empty_like(T)
    _k("radlam")(T, chi, S, dz, opa.ln_B, float(opa.lT_B[0]), 1.0 / float(opa.lT_B[1] - opa.lT_B[0]),
                 int(len(opa.lT_B)), nb, int(T.size), plane, nz, 1.0 / (dx * dx) + 1.0 / (dy * dy), out, size=plane)
    return out


def shear(a, ox, oy, fx, fy, kofs=0):
    """a: (..., nz', nx, ny) contiguous; ox/oy/fx/fy: per-level arrays indexed by k + kofs."""
    import cupy as cp

    a = cp.ascontiguousarray(a, dtype=cp.float64)
    nz, nx, ny = a.shape[-3], a.shape[-2], a.shape[-1]
    out = cp.empty_like(a)
    _k("shear")(a, ox, oy, fx, fy, int(nz), int(nx), int(ny), int(kofs), out)
    return out
