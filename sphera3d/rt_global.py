"""Radiative transfer of the star-in-a-box (global) model: long characteristics through the cell centres.

Rays run along the 26 lattice directions (3 axes, 6 face diagonals and 4 space diagonals, each both ways) or the
14 of the axes and space diagonals only. Along such a direction d = (a, b, c), a, b, c in {-1, 0, 1}, a ray through
a cell centre passes exactly through further cell centres, so no interpolation is needed: every cell lies on
exactly one ray of every direction. Weights (solid angle / 4 pi, one value per class, both senses of a direction):

    26 directions: axes 1/21, face diagonals 4/105, space diagonals 9/280
    14 directions: axes 1/15, space diagonals 3/40

Both sets integrate J, the flux and the Eddington tensor (all moments up to degree 4) of any intensity field exactly
(the 26-direction set also mu^6). Along each ray q = I - S is integrated in both senses with exact exponentials,
with the opacity varying exponentially in space between two cell centres (dtau = ds (chi1 - chi0) / ln(chi1/chi0))
and S linear in optical depth. In a global model the photosphere spans only about one cell, and the opacity changes
by orders of magnitude from one cell to the next: this is exact for the exponential stratification of such an
unresolved photosphere. (Tested alternatives on an AGB star, 1.3 H_p per cell: the trapezoidal optical depth of the
box model made the star 24% too faint; S linear in *space* with constant opacity per half cell made the escaping
continuum too bright and heated the upper atmosphere by 5% per step into a runaway. The exponential form gives
L = 0.81 L at t = 0 and keeps the upper atmosphere close to the 1D model's radiative equilibrium.) At the box
boundary the incoming intensity is zero (the box is surrounded by vacuum).

Heating, conservative: q of both senses is also integrated to the cell faces (half intervals of the same scheme),
and per ray the flux divergence of a cell is the difference of (I+ - I-) = (q+ - q-) between its two faces (S cancels
there, so thick cells keep full precision; at the box faces I+ - I- is +-I_exit). Q = -4 pi sum_d w_d d(I+ - I-)/ds.
Summed along a ray this telescopes to the intensity leaving the box, so the gas loses exactly the luminosity L
below, at every optical depth - also for a hot plume one cell wide reaching the surface (a centred difference of
cell-centre values, as in the box model, skips the cell itself: such a plume would radiate without cooling). No
thin/thick blending is needed. tau_min (the smallest optical depth to the box boundary over all directions) is
returned for the implicit radiative-relaxation factor of the driver.

Luminosity: every ray leaving the box carries I_exit (the intensity after the last half cell) through a tube of
cross-section dx^2 / |d| (lattice lines per unit area perpendicular to d), so

    L = 4 pi sum_d w_d (dx^2 / |d|) sum_rays I_exit(d)

= 4 pi times the direction average of the observed flux x distance^2. For a spherical star this is exact
independently of the angular quadrature (every direction sees the whole disc). The exit intensities of the +z
direction form an image of the star (used for the frames).
"""

import math
from typing import Any, List, Tuple

import numpy as np

W26 = {1: 1.0 / 21.0, 2: 4.0 / 105.0, 3: 9.0 / 280.0}     # by number of non-zero components
W14 = {1: 1.0 / 15.0, 3: 3.0 / 40.0}


def direction_pairs(n_rays: int) -> List[Tuple[Tuple[int, int, int], float]]:
    """[(d, w)] with one d per pair (first non-zero component positive); w = weight of each of +d and -d."""
    if n_rays not in (14, 26):
        raise ValueError("global_n_rays must be 14 or 26")
    wt = W26 if n_rays == 26 else W14
    out = []
    for a in (0, 1, -1):
        for b in (0, 1, -1):
            for c in (0, 1, -1):
                d = (a, b, c)
                nz = sum(1 for v in d if v != 0)
                if nz == 0 or nz not in wt:
                    continue
                first = next(v for v in d if v != 0)
                if first < 0:
                    continue
                out.append((d, wt[nz]))
    tot = 2.0 * sum(w for _, w in out)
    assert abs(tot - 1.0) < 1e-12, tot
    return out


def ray_starts(N: int, d: Tuple[int, int, int]):
    """Start cells (sx, sy, sz) and lengths of all rays of direction d through an N^3 grid (rays sorted by length,
    longest first)."""
    idx = np.arange(N)
    X, Y, Z = np.meshgrid(idx, idx, idx, indexing="ij")
    px, py, pz = X - d[0], Y - d[1], Z - d[2]
    outside = (px < 0) | (px >= N) | (py < 0) | (py >= N) | (pz < 0) | (pz >= N)
    sx, sy, sz = X[outside], Y[outside], Z[outside]
    L = np.full(sx.shape, N, dtype=np.int64)
    for s, dv in ((sx, d[0]), (sy, d[1]), (sz, d[2])):
        if dv == 1:
            L = np.minimum(L, N - s)
        elif dv == -1:
            L = np.minimum(L, s + 1)
    o = np.argsort(-L, kind="stable")
    return sx[o].astype(np.int32), sy[o].astype(np.int32), sz[o].astype(np.int32), L[o].astype(np.int32)


_SRC = r"""
__device__ __forceinline__ double phi_f(double x)
{
    return (x > 1.0e-6) ? (-expm1(-x) / x) : (1.0 - 0.5 * x);
}

// optical depth from a centre (chi c0) over a full interval to the next centre (c1) and over its first half, with
// chi exponential in space
__device__ __forceinline__ void taus(double c0, double c1, double ds, double* dt, double* th)
{
    double lr = log(c1 / c0);
    if (fabs(lr) < 1.0e-4) {
        *dt = 0.5 * (c0 + c1) * ds * (1.0 - lr * lr / 12.0);
        double cm = sqrt(c0 * c1);
        *th = 0.25 * (c0 + cm) * ds;
    } else {
        *dt = (c1 - c0) * ds / lr;
        double cm = sqrt(c0 * c1);
        *th = (cm - c0) * ds / lr;            // = (ds/2) (cm - c0) / ln(cm / c0)
    }
}

// one thread per (bin, ray) of one direction pair: forward sweep (+d) storing q+ at the faces, backward sweep (-d)
// storing (q+ - q-) at the faces, then the conservative flux divergence of every cell along the ray.
// qa / qb: scratch (nb, N^3), the value of face k+1/2 stored at cell k.
extern "C" __global__ void rtg_pair(const double* chi, const double* S, const int* sx, const int* sy, const int* sz,
                                    const int* len, int ddx, int ddy, int ddz, double ds, double w,
                                    int nrays, int nb, int N, double* qa, double* qb, double* divf,
                                    double* tmin, double* img)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)nb * nrays) return;
    int l = tid % nrays;
    int b = tid / nrays;
    long long N3 = (long long)N * N * N;
    long long base = (long long)b * N3;
    long long step = ((long long)ddx * N + ddy) * N + ddz;
    long long c0 = ((long long)sx[l] * N + sy[l]) * N + sz[l];
    int L = len[l];
    const double* ch = chi + base;
    const double* Sb = S + base;
    double* QA = qa + base;
    double* QB = qb + base;
    double* T = tmin + base;
    double dt, th;

    // forward (+d)
    long long c = c0;
    double cp = ch[c], sp = Sb[c];
    double q = -sp * exp(-0.5 * cp * ds);
    double tau = 0.5 * cp * ds;
    T[c] = fmin(T[c], tau);
    for (int k = 1; k < L; ++k) {
        long long cn = c + step;
        double cc = ch[cn], sc = Sb[cn];
        taus(cp, cc, ds, &dt, &th);
        double dS = sc - sp;
        QA[c] = q * exp(-th) - dS * phi_f(th) * (th / dt);        // q+ at the face between c and cn
        q = q * exp(-dt) - dS * phi_f(dt);
        tau += dt;
        T[cn] = fmin(T[cn], tau);
        c = cn; cp = cc; sp = sc;
    }
    double I_f = sp + q * exp(-0.5 * cp * ds);

    // backward (-d): QB[k] <- q+ - q- at face k+1/2
    q = -sp * exp(-0.5 * cp * ds);
    tau = 0.5 * cp * ds;
    T[c] = fmin(T[c], tau);
    for (int k = L - 2; k >= 0; --k) {
        long long cn = c - step;
        double cc = ch[cn], sc = Sb[cn];
        taus(cp, cc, ds, &dt, &th);
        double dS = sc - sp;
        double qface = q * exp(-th) - dS * phi_f(th) * (th / dt);   // q- at the face between cn and c
        QB[cn] = QA[cn] - qface;
        q = q * exp(-dt) - dS * phi_f(dt);
        tau += dt;
        T[cn] = fmin(T[cn], tau);
        c = cn; cp = cc; sp = sc;
    }
    double I_b = sp + q * exp(-0.5 * cp * ds);

    // conservative divergence: (I+ - I-)(face k+1/2) - (I+ - I-)(face k-1/2); box faces: I_f and -I_b
    double* D = divf + base;
    c = c0;
    double lo = -I_b;
    for (int k = 0; k < L; ++k) {
        double hi = (k == L - 1) ? I_f : QB[c];
        D[c] += w * (hi - lo) / ds;
        lo = hi;
        c += step;
    }
    atomicAdd(img + 2 * (long long)l, I_f);
    atomicAdd(img + 2 * (long long)l + 1, I_b);
}
"""

_MOD = None


def _module():
    global _MOD
    if _MOD is None:
        import cupy as cp
        _MOD = cp.RawModule(code=_SRC, options=("-std=c++11",))
    return _MOD


class GlobalRT:
    def __init__(self, xp: Any, N: int, dx: float, n_rays: int = 26):
        from .gpu_ops import is_cupy
        self.xp = xp
        self.N = N
        self.dx = float(dx)
        self.pairs = direction_pairs(n_rays)
        self.gpu = is_cupy(xp)
        self.rays = []
        for d, w in self.pairs:
            sx, sy, sz, L = ray_starts(N, d)
            norm = math.sqrt(sum(v * v for v in d))
            entry = {"d": d, "w": w, "ds": self.dx * norm, "area": self.dx ** 2 / norm, "n": len(L),
                     "sx": sx, "sy": sy, "sz": sz, "L": L}
            if self.gpu:
                entry["dev"] = tuple(xp.asarray(a) for a in (sx, sy, sz, L))
            else:
                Lmax = int(L.max())
                k = np.arange(Lmax)[:, None]
                valid = k < L[None, :]
                flat = (((sx[None, :] + k * d[0]) * N + (sy[None, :] + k * d[1])) * N + (sz[None, :] + k * d[2]))
                entry["idx"] = np.where(valid, flat, 0).astype(np.int64)
                entry["valid"] = valid
            self.rays.append(entry)
        self.z_pair = next(i for i, e in enumerate(self.rays) if e["d"] == (0, 0, 1))
        self.last_images = None

    # ------------------------------------------------------------------ solve
    def solve(self, chi: Any, S: Any):
        """chi, S: (n_bin, N, N, N). Returns (Q [erg/cm^3/s] (N,N,N), L_out [erg/s] (0-d array), div F / 4 pi per
        bin, tau_min per bin). -sum(Q) dV = L_out exactly. The exit intensities (summed over bins) of every pair are
        kept in self.last_images."""
        xp = self.xp
        nb = chi.shape[0]
        N = self.N
        N3 = N ** 3
        chi = xp.ascontiguousarray(xp.maximum(chi, 1e-300), dtype=xp.float64)
        S = xp.ascontiguousarray(S, dtype=xp.float64)
        divf = xp.zeros((nb, N, N, N))
        tmin = xp.full((nb, N, N, N), 1.0e300)
        images = []
        if self.gpu:
            k = _module().get_function("rtg_pair")
            qa = xp.empty((nb, N, N, N))
            qb = xp.empty((nb, N, N, N))
            for e in self.rays:
                img = xp.zeros(2 * e["n"])
                nthr = nb * e["n"]
                sx, sy, sz, L = e["dev"]
                k(((nthr + 127) // 128,), (128,),
                  (chi, S, sx, sy, sz, L, np.int32(e["d"][0]), np.int32(e["d"][1]), np.int32(e["d"][2]),
                   np.float64(e["ds"]), np.float64(e["w"]), np.int32(e["n"]), np.int32(nb), np.int32(N),
                   qa, qb, divf, tmin, img))
                images.append(img.reshape(e["n"], 2))
        else:
            cf = chi.reshape(nb, N3)
            sf = S.reshape(nb, N3)
            df = divf.reshape(nb, N3)
            tf = tmin.reshape(nb, N3)
            for e in self.rays:
                images.append(self._pair_numpy(e, cf, sf, df, tf))
        self.last_images = images
        lum = 0.0
        for e, img in zip(self.rays, images):
            lum = lum + (4.0 * math.pi * e["w"] * e["area"]) * xp.sum(img)
        Q = -4.0 * math.pi * xp.sum(divf, axis=0)
        return Q, lum, divf, tmin

    def _pair_numpy(self, e, cf, sf, df, tf):
        """NumPy version of rtg_pair for all rays of one pair at once (rays in the columns of e['idx'])."""
        idx, valid, L = e["idx"], e["valid"], e["L"]
        ds, w = e["ds"], e["w"]
        nb = cf.shape[0]
        Lmax, nr = idx.shape
        c = cf[:, idx]                                    # (nb, Lmax, nr)
        s = sf[:, idx]
        # interval k-1 -> k (stored at k): full optical depth, and half optical depths from each end
        lr = np.zeros_like(c)
        lr[:, 1:] = np.log(c[:, 1:] / c[:, :-1])
        small = np.abs(lr) < 1e-4
        cm = np.ones_like(c)
        cm[:, 1:] = np.sqrt(c[:, 1:] * c[:, :-1])
        lr_s = np.where(small, 1.0, lr)
        dt = np.zeros_like(c)
        dt[:, 1:] = np.where(small[:, 1:], 0.5 * (c[:, 1:] + c[:, :-1]) * ds * (1.0 - lr[:, 1:] ** 2 / 12.0),
                             (c[:, 1:] - c[:, :-1]) * ds / lr_s[:, 1:])
        thf = np.zeros_like(c)          # from centre k-1 to the face (forward)
        thb = np.zeros_like(c)          # from centre k to the face (backward)
        thf[:, 1:] = np.where(small[:, 1:], 0.25 * (c[:, :-1] + cm[:, 1:]) * ds, (cm[:, 1:] - c[:, :-1]) * ds / lr_s[:, 1:])
        thb[:, 1:] = np.where(small[:, 1:], 0.25 * (c[:, 1:] + cm[:, 1:]) * ds, (c[:, 1:] - cm[:, 1:]) * ds / lr_s[:, 1:])

        def phi(x):
            return np.where(x > 1e-6, -np.expm1(-x) / np.maximum(x, 1e-300), 1.0 - 0.5 * x)

        qf = np.empty_like(c)            # q+ at the centres
        qfF = np.zeros_like(c)           # q+ at face k-1/2 (stored at k, k >= 1)
        tauf = np.empty_like(c)
        qf[:, 0] = -s[:, 0] * np.exp(-0.5 * c[:, 0] * ds)
        tauf[:, 0] = 0.5 * c[:, 0] * ds
        for k in range(1, Lmax):
            dS = s[:, k] - s[:, k - 1]
            safe = np.maximum(dt[:, k], 1e-300)
            qfF[:, k] = qf[:, k - 1] * np.exp(-thf[:, k]) - dS * phi(thf[:, k]) * (thf[:, k] / safe)
            qf[:, k] = qf[:, k - 1] * np.exp(-dt[:, k]) - dS * phi(dt[:, k])
            tauf[:, k] = tauf[:, k - 1] + dt[:, k]
        last = L - 1
        ar = np.arange(nr)
        I_f = s[:, last, ar] + qf[:, last, ar] * np.exp(-0.5 * c[:, last, ar] * ds)
        qdF = np.zeros_like(c)           # q+ - q- at face k-1/2 (stored at k)
        taub = np.zeros_like(c)
        qcur = np.zeros((nb, nr))
        tcur = np.zeros((nb, nr))
        for k in range(Lmax - 1, -1, -1):
            start = (k == last)[None, :]
            inner = (k < last)[None, :]
            if k + 1 < Lmax:
                dS = s[:, k] - s[:, k + 1]
                safe = np.maximum(dt[:, k + 1], 1e-300)
                qface = qcur * np.exp(-thb[:, k + 1]) - dS * phi(thb[:, k + 1]) * (thb[:, k + 1] / safe)
                qdF[:, k + 1] = np.where(inner, qfF[:, k + 1] - qface, qdF[:, k + 1])
                step_q = qcur * np.exp(-dt[:, k + 1]) - dS * phi(dt[:, k + 1])
                step_t = tcur + dt[:, k + 1]
            else:
                step_q, step_t = qcur, tcur
            qcur = np.where(start, -s[:, k] * np.exp(-0.5 * c[:, k] * ds), np.where(inner, step_q, 0.0))
            tcur = np.where(start, 0.5 * c[:, k] * ds, np.where(inner, step_t, 0.0))
            taub[:, k] = tcur
        I_b = s[:, 0] + qcur * np.exp(-0.5 * c[:, 0] * ds)
        # faces: lower face of k = qdF[k] (k >= 1) or -I_b (k = 0); upper = qdF[k+1] or I_f (k = last)
        lo = qdF.copy()
        lo[:, 0] = -I_b
        hi = np.zeros_like(c)
        hi[:, :-1] = qdF[:, 1:]
        hi[:, last, ar] = I_f
        dv = w * (hi - lo) / ds
        v = valid
        flat = idx[v]
        df[:, flat] += dv[:, v]
        tf[:, flat] = np.minimum(tf[:, flat], np.minimum(tauf[:, v], taub[:, v]))
        return np.stack([I_f.sum(axis=0), I_b.sum(axis=0)], axis=1)

    def image_z(self):
        """Emergent intensity (summed over bins) of the rays leaving through the +z face: (N, N) image [x, y]."""
        xp = self.xp
        e = self.rays[self.z_pair]
        img = self.last_images[self.z_pair][:, 0]
        out = xp.zeros((self.N, self.N))
        sx = e["dev"][0] if self.gpu else e["sx"]
        sy = e["dev"][1] if self.gpu else e["sy"]
        out[sx, sy] = img
        return out
