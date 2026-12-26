"""Spherical LTE radiative transfer for the box-in-a-star (``rt_geometry = "spherical"``).

Geometry. The box is a patch of a spherical shell: height z = r - R1, horizontal coordinates = arc length on the
sphere of radius R1 (the hydrodynamics stays Cartesian). A ray is a straight line in real space with impact
parameter p (closest approach to the centre of the star) and azimuth phi; at radius r it has

    direction cosine     mu(r) = sqrt(1 - p^2 / r^2)            (grows with r: rays become radial outward)
    path coordinate      s(r)  = sqrt(r^2 - p^2)
    angle from closest approach   psi(r) = atan2(s, p)          (horizontal position = R1 psi along phi)

Two kinds of rays (impact-parameter rays, as in 1D spherical codes):

* core rays, p < r_bottom: from Gauss-Legendre angles on [mu_min, 1] at the stellar surface r = R1, where the
  emergent flux forms (mu_min = sqrt(1 - r_b^2/R1^2) separates rays that reach the box bottom); they cross every
  level, upward and downward along the same line;
* tangent rays, p = r of ``n_tangent`` levels spread evenly in height through the box: they enter at the top,
  go down to their turning level, turn and go back up on the other half of the line; their down-going and
  up-going halves are at different horizontal positions. They carry the near-horizontal directions that core
  rays cannot reach in the upper layers (mu < sqrt(1 - r_b^2/r^2)) - the geometric dilution of the radiation
  field in extended atmospheres.

Each line family (p, phi) is integrated with the same q = I - S scheme as the plane-parallel solver
(rt.py), with optical-depth steps dtau = (s_k - s_k-1) (chi_k - chi_k-1) / ln(chi_k / chi_k-1) (opacity exponential in space) along the exact straight path.

Angle quadrature at level k (J = Sum w I): core rays by the exact change of variables mu_s -> mu_k,
W = w_GL (R1/r_k)^2 mu_s/mu_k (covers mu in [mu_min(k), 1], mu_min = sqrt(1 - r_b^2/r_k^2)); tangent rays by the
trapezoid rule on [0, mu_min(k)] over the tangent rays present at that level (constant end extensions); the
weights at each level are normalised to 1 (J = S for an isotropic field). Heating as in rt.py: J - S form in
optically thin layers, -div F (derivative of I along each straight ray) in thick ones, blended per bin.

Plane-parallel limit: for R1 -> infinity mu_min -> 0, the tangent weights vanish and the core rays become the
plane-parallel rays (same Gauss-Legendre angles and weights, same shears), so the two solvers agree.
"""

import math
from typing import Any

import numpy as np


def spherical_rays(z: np.ndarray, R1: float, dx: float, dy: float, n_mu: int, n_phi: int, n_tangent: int) -> dict:
    """Ray families for the spherical solver. Arrays are (n_fam, nz) unless noted; levels below a family's
    turning level have zero weight."""
    if n_phi % 2:
        raise ValueError("spherical radiative transfer needs an even n_phi (tangent rays come in phi, phi+pi pairs)")
    z = np.asarray(z, dtype=np.float64)
    nz = len(z)
    r = R1 + z
    rb = r[0]
    x, wgt = np.polynomial.legendre.leggauss(n_mu)
    # core-ray angles: Gauss-Legendre on [mu_min, 1] at the stellar surface r_s = R1 (z = 0), where the emergent
    # flux forms (mu_min = sqrt(1 - r_b^2/r_s^2): rays reaching the box bottom); other levels by the exact change
    # of variables. (Defining them at the box bottom instead crowds them at the surface: -60 K in Teff for the Sun.)
    z_s = 0.0 if z[0] < 0.0 else float(z[0])
    r_s = R1 + z_s
    mu_min_s = math.sqrt(max(-(z[0] - z_s) * (2.0 * R1 + z[0] + z_s), 0.0)) / r_s
    mu_c = mu_min_s + (1.0 - mu_min_s) * 0.5 * (x + 1.0)
    w_gl = (1.0 - mu_min_s) * 0.5 * wgt
    phis = (np.arange(n_phi) + 0.5) * 2.0 * math.pi / n_phi
    # tangent rays turn at levels spread evenly in height through the box (roughly uniform in mu^2 at the top)
    if n_tangent > 0:
        z_t = np.linspace(z[1], z[nz - 2], n_tangent)
        k_tan = np.unique([int(np.argmin(np.abs(z - zt))) for zt in z_t])
    else:
        k_tan = np.array([], int)

    # per impact parameter ("node"): p, first level, path coordinate, psi(r), mu(r). All differences of nearly
    # equal large numbers are avoided (r^2 - r_j^2 = (z - z_j)(2 R1 + z + z_j)), so the geometry stays accurate
    # for any R1 and reduces smoothly to the plane-parallel one.
    def d_r2(j):
        return (z - z[j]) * (2.0 * R1 + z + z[j])                   # r^2 - r_j^2
    nodes = []
    for mc in mu_c:
        p = r_s * math.sqrt(max(1.0 - mc * mc, 0.0))
        s0 = math.sqrt(max((r_s * mc) ** 2 - (r_s * mu_min_s) ** 2, 0.0))   # sqrt(r_b^2 - p^2)
        s_abs = np.sqrt(np.maximum(d_r2(0) + s0 * s0, 0.0))         # sqrt(r^2 - p^2)
        s_rel = d_r2(0) / (s_abs + s0)                              # path length from the box bottom
        psi = np.arctan2(p * s_rel, p * p + s_abs * s0)             # angle travelled since the box bottom
        nodes.append({"core": True, "p": p, "k0": 0, "s": s_rel, "psi": psi, "psi_dn": psi, "mu": s_abs / r})
    for kt in k_tan:
        p = r[kt]
        s_abs = np.sqrt(np.maximum(d_r2(int(kt)), 0.0))           # path length from the turning point
        s_abs[:kt] = 0.0
        psi = np.arctan2(s_abs, p)
        nodes.append({"core": False, "p": p, "k0": int(kt), "s": s_abs, "psi": psi, "psi_dn": -psi, "mu": s_abs / r})
    n_core = len(mu_c)

    # angle weights per node and level (integral over mu in [0, 1], normalised to 1 at every level)
    W = np.zeros((len(nodes), nz))
    dr2_b = d_r2(0)
    for k in range(nz):
        mu_min = math.sqrt(max(dr2_b[k], 0.0)) / r[k]               # sqrt(1 - r_b^2 / r_k^2)
        for i in range(n_core):
            W[i, k] = w_gl[i] * (r_s / r[k]) ** 2 * mu_c[i] / max(nodes[i]["mu"][k], 1e-300)
        # the change of variables has an inverse-square-root singularity at mu_k -> 0 (below r_s the lowest core
        # rays are nearly horizontal): with 2 angles at r_b / R1 = 0.93 its weights gave K/J = 0.38 instead of 1/3
        # (+15% deep diffusive flux). Smallest change of the weights that integrates mu^0 and mu^2 exactly over
        # [mu_min, 1] (unchanged at r_s, where Gauss-Legendre already does; kept as is if it would go negative)
        if n_core >= 2:
            mk = np.array([nodes[i]["mu"][k] for i in range(n_core)])
            A = np.vstack([np.ones(n_core), mk * mk])
            M = np.array([1.0 - mu_min, (1.0 - mu_min ** 3) / 3.0])
            wg = W[:n_core, k].copy()
            try:
                lam = np.linalg.solve(A @ A.T, M - A @ wg)
                wn = wg + A.T @ lam
                if np.all(wn > 0.0):
                    W[:n_core, k] = wn
            except np.linalg.LinAlgError:
                pass
        tan_here = [j for j in range(n_core, len(nodes)) if nodes[j]["k0"] <= k]
        if tan_here and mu_min > 0.0:
            m = np.array([nodes[j]["mu"][k] for j in tan_here])
            order = np.argsort(m)
            ms = m[order]
            wt = np.zeros(len(ms))
            if len(ms) == 1:
                wt[0] = mu_min
            else:
                wt[0] = ms[0] + 0.5 * (ms[1] - ms[0])
                for a in range(1, len(ms) - 1):
                    wt[a] = 0.5 * (ms[a + 1] - ms[a - 1])
                wt[-1] = 0.5 * (ms[-1] - ms[-2]) + (mu_min - ms[-1])
            for a, j in enumerate(np.array(tan_here)[order]):
                W[j, k] = max(wt[a], 0.0)
        else:                                       # no tangent ray here: lowest core ray covers [0, mu_min]
            i_low = int(np.argmin([nodes[i]["mu"][k] for i in range(n_core)]))
            W[i_low, k] += mu_min
        W[:, k] /= W[:, k].sum()

    fam = {"core": [], "k0": [], "s": [], "mu_top": [], "w": [], "sxu": [], "syu": [], "sxd": [], "syd": []}
    for n, nd in enumerate(nodes):
        for ph in phis:
            fam["core"].append(nd["core"])
            fam["k0"].append(nd["k0"])
            fam["s"].append(nd["s"])
            fam["mu_top"].append(nd["mu"][-1])
            fam["w"].append(W[n] / (2.0 * n_phi))        # per direction (up and down) of this family
            fam["sxu"].append(R1 * nd["psi"] * math.cos(ph) / dx)
            fam["syu"].append(R1 * nd["psi"] * math.sin(ph) / dy)
            fam["sxd"].append(R1 * nd["psi_dn"] * math.cos(ph) / dx)
            fam["syd"].append(R1 * nd["psi_dn"] * math.sin(ph) / dy)
    out = {k: np.asarray(v) for k, v in fam.items()}
    out["n_core_nodes"] = n_core
    out["tangent_levels"] = k_tan
    return out


def _shift_sample(a, sx: float, sy: float):
    """Periodic bilinear sample of planes a[..., nx, ny] at (ix + sx, iy + sy) (same formula as the GPU kernel)."""
    nx, ny = a.shape[-2], a.shape[-1]
    ox, oy = math.floor(sx), math.floor(sy)
    fx, fy = sx - ox, sy - oy
    x0 = (np.arange(nx) + ox) % nx
    y0 = (np.arange(ny) + oy) % ny
    x1, y1 = (x0 + 1) % nx, (y0 + 1) % ny
    return ((1.0 - fx) * ((1.0 - fy) * a[..., x0[:, None], y0[None, :]] + fy * a[..., x0[:, None], y1[None, :]])
            + fx * ((1.0 - fy) * a[..., x1[:, None], y0[None, :]] + fy * a[..., x1[:, None], y1[None, :]]))


def lagrange3(s, k, k0, nz):
    """Weights (w_a, w_b, w_c) and levels (a, b, c) of the 3-point Lagrange derivative at level k of a ray with path
    coordinate s on levels k0 .. nz-1: central inside, one-sided 3-point at the top; 2-point if only 2 levels. On a
    tangent ray s ~ sqrt(r - p) near the turning level, so the two spacings above it keep the ratio sqrt(2) - 1 at
    any resolution and the plain central difference stayed first order there (an O(dz^1/2) error)."""
    if nz - k0 < 3:
        h = s[k0 + 1] - s[k0]
        return (-1.0 / h, 1.0 / h, 0.0), (k0, k0 + 1, k0 + 1)
    if k >= nz - 1:
        a1, a2 = s[nz - 2] - s[nz - 3], s[nz - 1] - s[nz - 2]
        return ((a2 / (a1 * (a1 + a2)), -(a1 + a2) / (a1 * a2), (2.0 * a2 + a1) / (a2 * (a1 + a2))),
                (nz - 3, nz - 2, nz - 1))
    h1, h2 = s[k] - s[k - 1], s[k + 1] - s[k]
    return (-h2 / (h1 * (h1 + h2)), (h2 - h1) / (h1 * h2), h1 / (h2 * (h1 + h2))), (k - 1, k, k + 1)


def _ray_derivative(I_, D_, s, k0, nz):
    """dI/ds on levels k0 .. nz-1 (lagrange3); at k0 that of the level above (core rays: the bottom diffusion
    condition flattens q_up between the two lowest levels; tangent rays: zero weight at the turning level)."""
    for k in range(k0 + 1, nz):
        (wa, wb, wc), (a, b, c) = lagrange3(s, k, k0, nz)
        D_[k] = wa * I_[a] + wb * I_[b] + wc * I_[c]
    D_[k0] = D_[k0 + 1]


def _interval(c0, c1, ds):
    from .rt import _log_mean
    dtau = _log_mean(np, c0, c1) * ds                    # chi exponential in space (rt.py)
    e = np.exp(-dtau)
    phi = np.where(dtau > 1.0e-6, -np.expm1(-dtau) / np.maximum(dtau, 1.0e-300), 1.0 - 0.5 * dtau)
    return dtau, e, phi


class SphericalRT:
    """Spherical formal solution and heating rate; NumPy (CPU) or fused CUDA kernels (GPU)."""

    def __init__(self, xp: Any, nx: int, ny: int, nz: int, dx: float, dy: float, z: np.ndarray, R1: float,
                 n_mu: int, n_phi: int, n_tangent: int, tau_blend: float = 0.3):
        from .gpu_ops import is_cupy

        self.xp = xp
        self.gpu = is_cupy(xp)
        self.nx, self.ny, self.nz = nx, ny, nz
        self.tau_blend = tau_blend
        self.hz = np.diff(np.asarray(z, dtype=np.float64))
        self.rays = spherical_rays(z, R1, dx, dy, n_mu, n_phi, n_tangent)
        self.n_fam = len(self.rays["k0"])
        self._dev = None
        self.single = False              # GPU: 32-bit arithmetic inside the solver (gpu_rt.py)

    # ------------------------------------------------------------------ CPU (NumPy)
    def _solve_numpy(self, chi, S, ttop, ray=None):
        R = self.rays
        nf, nz = self.n_fam, self.nz
        nb = chi.shape[0]
        shape = (nb, self.nx, self.ny)
        jms = np.zeros_like(S)
        divF = np.zeros_like(S)
        flux = np.zeros((self.nx, self.ny))
        for f in range(nf):
            k0 = int(R["k0"][f])
            s = R["s"][f]
            sxu, syu, sxd, syd = R["sxu"][f], R["syu"][f], R["sxd"][f], R["syd"][f]
            QU = np.zeros((nz,) + shape); QD = np.zeros((nz,) + shape)
            IU = np.zeros((nz,) + shape); ID = np.zeros((nz,) + shape)
            if ray is not None:                # gas interpolated to the ray, tables looked up there (ray_tables.py)
                def pt(k, sx, sy):
                    return ray.point(*(_shift_sample(a[k], sx[k], sy[k]) for a in (ray.LT, ray.LP, ray.LR)))
                tangent = not bool(R["core"][f])
                B = pt(nz - 1, sxd, syd)
                ext = np.exp(-np.exp(B[3]) * _shift_sample(ray.H, sxd[nz - 1], syd[nz - 1]) / R["mu_top"][f])
                q = -B[5] * ext
                QD[nz - 1], ID[nz - 1] = q, q + B[5]
                I_in = B[5] * (1.0 - ext)
                for k in range(nz - 2, k0 - 1, -1):
                    A = pt(k, sxd, syd)
                    E, _, Ad, _ = ray.compose(A, B, s[k], s[k + 1], tangent)
                    q = q * E + Ad
                    QD[k], ID[k] = q, q + A[5]
                    B = A
                A = pt(k0, sxu, syu)
                if tangent:
                    q = ID[k0] - A[5]                                     # turning point: I_up = I_dn
                for k in range(k0 + 1, nz):
                    B = pt(k, sxu, syu)
                    E, Au, _, tau = ray.compose(A, B, s[k - 1], s[k], tangent)
                    if k == k0 + 1:
                        if not tangent:
                            q = np.maximum(-(B[5] - A[5]) / np.maximum(tau, 1.0), -A[5])   # bottom as below
                        QU[k0], IU[k0] = q, q + A[5]
                    q = q * E - Au
                    QU[k], IU[k] = q, q + B[5]
                    A = B
                s_prev = A[5]
            else:
                # downward sweep (down-branch positions)
                c_hi = _shift_sample(chi[:, nz - 1], sxd[nz - 1], syd[nz - 1])
                s_hi = _shift_sample(S[:, nz - 1], sxd[nz - 1], syd[nz - 1])
                ext = np.exp(-_shift_sample(ttop, sxd[nz - 1], syd[nz - 1]) / R["mu_top"][f])
                q = -s_hi * ext
                QD[nz - 1], ID[nz - 1] = q, q + s_hi
                I_in = s_hi * (1.0 - ext)
                for k in range(nz - 2, k0 - 1, -1):
                    c_lo = _shift_sample(chi[:, k], sxd[k], syd[k])
                    s_lo = _shift_sample(S[:, k], sxd[k], syd[k])
                    _, e, phi = _interval(c_lo, c_hi, s[k + 1] - s[k])
                    q = q * e + (s_hi - s_lo) * phi
                    QD[k], ID[k] = q, q + s_lo
                    c_hi, s_hi = c_lo, s_lo
                # upward sweep (up-branch positions)
                c_prev = _shift_sample(chi[:, k0], sxu[k0], syu[k0])
                s_prev = _shift_sample(S[:, k0], sxu[k0], syu[k0])
                if R["core"][f]:
                    c1 = _shift_sample(chi[:, 1], sxu[1], syu[1])
                    s1 = _shift_sample(S[:, 1], sxu[1], syu[1])
                    dtau0, _, _ = _interval(c_prev, c1, s[1] - s[0])
                    q = np.maximum(-(s1 - s_prev) / np.maximum(dtau0, 1.0), -s_prev)   # diffusion at the bottom: dS/dtau over at least unit optical depth, I_up >= 0
                else:
                    q = ID[k0] - s_prev                                       # turning point: I_up = I_dn
                QU[k0], IU[k0] = q, q + s_prev
                for k in range(k0 + 1, nz):
                    c_k = _shift_sample(chi[:, k], sxu[k], syu[k])
                    s_k = _shift_sample(S[:, k], sxu[k], syu[k])
                    _, e, phi = _interval(c_prev, c_k, s[k] - s[k - 1])
                    q = q * e - (s_k - s_prev) * phi
                    QU[k], IU[k] = q, q + s_k
                    c_prev, s_prev = c_k, s_k
            I_out = q + s_prev
            # dI/ds along both halves (s increasing upward)
            DU = np.zeros_like(IU); DD = np.zeros_like(ID)
            for I_, D_ in ((IU, DU), (ID, DD)):
                _ray_derivative(I_, D_, s, k0, nz)
            for k in range(k0, nz):
                w = R["w"][f][k]
                if w == 0.0:
                    continue
                jms[:, k] += w * (_shift_sample(QU[k], -sxu[k], -syu[k]) + _shift_sample(QD[k], -sxd[k], -syd[k]))
                divF[:, k] += w * (_shift_sample(DU[k], -sxu[k], -syu[k]) - _shift_sample(DD[k], -sxd[k], -syd[k]))
            wt = R["w"][f][nz - 1] * R["mu_top"][f]
            flux += 4.0 * math.pi * wt * (_shift_sample(I_out.sum(axis=0), -sxu[nz - 1], -syu[nz - 1])
                                          - _shift_sample(I_in.sum(axis=0), -sxd[nz - 1], -syd[nz - 1]))
        tau_v = np.empty_like(chi)
        tau_v[:, -1] = ttop
        acc = np.zeros(shape)
        for k in range(nz - 2, -1, -1):
            acc = acc + 0.5 * (chi[:, k + 1] + chi[:, k]) * self.hz[k]
            tau_v[:, k] = ttop + acc
        wJ = np.exp(-tau_v / self.tau_blend)
        Q = 4.0 * math.pi * np.sum(wJ * chi * jms - (1.0 - wJ) * divF, axis=0)
        return Q, flux, jms

    # ------------------------------------------------------------------ GPU
    def _device_arrays(self):
        import cupy as cp

        if self._dev is None:
            R = self.rays
            d = {}
            for tag in ("u", "d"):
                sx, sy = R["sx" + tag], R["sy" + tag]
                for sign, name in ((1.0, "g"), (-1.0, "x")):       # g = gather (to ray frame), x = back
                    ax, ay = sign * sx, sign * sy
                    ox, oy = np.floor(ax), np.floor(ay)
                    d[f"{name}{tag}_ox"] = cp.asarray(ox.astype(np.int32))
                    d[f"{name}{tag}_oy"] = cp.asarray(oy.astype(np.int32))
                    d[f"{name}{tag}_fx"] = cp.asarray(ax - ox)
                    d[f"{name}{tag}_fy"] = cp.asarray(ay - oy)
            d["s"] = cp.asarray(np.ascontiguousarray(R["s"], dtype=np.float64))
            d["k0"] = cp.asarray(R["k0"].astype(np.int32))
            d["core"] = cp.asarray(R["core"].astype(np.int32))
            d["mu_top"] = cp.asarray(R["mu_top"].astype(np.float64))
            d["w"] = cp.asarray(np.ascontiguousarray(R["w"], dtype=np.float64))
            d["wmt"] = cp.asarray((4.0 * math.pi * R["w"][:, -1] * R["mu_top"]).astype(np.float64))
            d["hz"] = cp.asarray(self.hz)
            if self.single:                   # path lengths start at the box bottom or the turning point: small numbers
                d = {k: v.astype(cp.float32) if v.dtype == cp.float64 else v for k, v in d.items()}
            self._dev = d
        return self._dev

    def solve(self, chi, S, ttop, want_jms=True, ray=None):
        """Q, emergent flux and J - S per bin (on the GPU None with want_jms = False: saves n_bin x cells). ray:
        ray_tables.RayTables with the state of the gas (lookups on the ray); None = chi, S interpolated to the ray."""
        if not self.gpu:
            return self._solve_numpy(np.asarray(chi), np.asarray(S), np.asarray(ttop), ray)
        import cupy as cp
        from .gpu_rt import WorkBuffers, _launch, _module, ray_args

        d = self._device_arrays()
        mod = _module(self.single)
        fp, nby = (cp.float32, 4) if self.single else (cp.float64, 8)
        nb = int(chi.shape[0])
        nz, nx, ny, nf = self.nz, self.nx, self.ny, self.n_fam
        c = lambda a: cp.ascontiguousarray(a, dtype=fp)      # (single: converted chunk by chunk below)
        ttop = c(ttop)
        if ray is not None and self.single:
            ray = ray.single()
        # The intensity arrays hold one value per ray family x bin x cell: for 80 families x 8 bins x 96^3 that is
        # 4.5 GB each (18 GB for the four), more than the GPU has (on Windows the driver then silently spills to
        # system RAM and the GPU waits on PCIe most of the time). The heating, J - S and the flux are sums over
        # families and bins, so they are processed in chunks that fit (gpu_rt.rt_chunks) and accumulated by the
        # kernels (rts_heat and rts_flux add to Q, J - S and the flux).
        pl = nx * ny
        def make(nfc, nbc):
            e = lambda *shape: cp.empty(shape, dtype=fp)
            return dict(QU=e(nfc, nbc, nz, nx, ny), QD=e(nfc, nbc, nz, nx, ny), DU=e(nfc, nbc, nz, nx, ny),
                        DD=e(nfc, nbc, nz, nx, ny), FO=e(nfc, nbc, nx, ny), FI=e(nfc, nbc, nx, ny),
                        tau_v=e(nbc, nz, nx, ny))     # vertical tau of the bins of one chunk

        if getattr(self, "_work", None) is None:
            self._work = WorkBuffers()        # kept from the second call on (gpu_rt.WorkBuffers)
        (nfc, nbc), wb = self._work.get(nb, nf, nb, (4 * nz + 2) * pl * nby, nz * pl * nby, make)
        self._chunks = (nfc, nbc, nb)
        self.chunk_families = nfc
        QU, QD, DU, DD, FO, FI, tau_v = (wb[k] for k in ("QU", "QD", "DU", "DD", "FO", "FI", "tau_v"))
        Q = cp.zeros((nz, nx, ny), dtype=fp); flux = cp.zeros((nx, ny), dtype=fp)
        jms = cp.zeros((nb, nz, nx, ny), dtype=fp) if want_jms else cp.zeros(1, dtype=fp)
        i32 = np.int32

        def sl(name, f0, f1):
            return cp.ascontiguousarray(d[name][f0:f1])

        def part(a, n, m, *shape):        # the first n x m pairs of a chunk buffer, contiguous
            return a.reshape(-1)[:n * m * int(np.prod(shape))].reshape(n, m, *shape)

        fam = []
        for f0 in range(0, nf, nfc):
            f1 = min(nf, f0 + nfc)
            fam.append((f1 - f0, {k: sl(k, f0, f1) for k in (
                "gu_ox", "gu_oy", "gu_fx", "gu_fy", "gd_ox", "gd_oy", "gd_fx", "gd_fy", "xu_ox", "xu_oy", "xu_fx",
                "xu_fy", "xd_ox", "xd_oy", "xd_fx", "xd_fy", "s", "k0", "core", "mu_top", "w", "wmt")}))
        for b0 in range(0, nb, nbc):
            b1 = min(nb, b0 + nbc)
            m = b1 - b0
            tv = tau_v[:m]
            chi_c = c(chi[b0:b1])
            S_c = None if ray is not None else c(S[b0:b1])
            _launch(mod.get_function("rt_tau"), m * pl,
                    (chi_c, ttop[b0:b1], d["hz"], tv, i32(m), i32(nz), i32(nx), i32(ny)))
            jm = jms[b0:b1] if want_jms else jms
            for n, g in fam:
                qu, qd, du, dd = (part(a, n, m, nz, nx, ny) for a in (QU, QD, DU, DD))
                fo_b, fi_b = part(FO, n, m, nx, ny), part(FI, n, m, nx, ny)
                if ray is not None:
                    kern, lead = "rts_sweep_tab", ray_args(ray, b0)
                else:
                    kern, lead = "rts_sweep", (chi_c, S_c, ttop[b0:b1])
                _launch(mod.get_function(kern), n * m * pl,
                        lead + (g["gu_ox"], g["gu_oy"], g["gu_fx"], g["gu_fy"], g["gd_ox"],
                         g["gd_oy"], g["gd_fx"], g["gd_fy"], g["s"], g["k0"], g["core"], g["mu_top"],
                         qu, qd, du, dd, fo_b, fi_b, i32(n), i32(m), i32(nz), i32(nx), i32(ny)))
                _launch(mod.get_function("rts_heat"), nz * pl,
                        (chi_c, tv, qu, qd, du, dd, g["xu_ox"], g["xu_oy"], g["xu_fx"], g["xu_fy"],
                         g["xd_ox"], g["xd_oy"], g["xd_fx"], g["xd_fy"], g["w"], Q, jm,
                         fp(self.tau_blend), i32(n), i32(m), i32(nz), i32(nx), i32(ny), i32(want_jms)))
                fo = cp.ascontiguousarray(cp.sum(fo_b, axis=1)); fi = cp.ascontiguousarray(cp.sum(fi_b, axis=1))
                _launch(mod.get_function("rts_flux"), pl,
                        (fo, fi, g["xu_ox"], g["xu_oy"], g["xu_fx"], g["xu_fy"], g["xd_ox"], g["xd_oy"], g["xd_fx"],
                         g["xd_fy"], g["wmt"], flux, i32(n), i32(nz), i32(nx), i32(ny)))
        f8 = lambda a: a.astype(cp.float64, copy=False)
        return f8(Q), f8(flux), (f8(jms) if want_jms else None)
