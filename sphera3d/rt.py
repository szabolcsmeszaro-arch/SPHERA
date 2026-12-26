"""LTE radiative transfer for the 3D box: binned opacities, long characteristics, q = I - S formulation.

For every opacity bin b the transfer equation dI/dtau = S - I (tau measured along the ray) is solved for
q = I - S, which obeys dq/dtau = -q - dS/dtau. With S linear in tau between grid points the exact update is

    q_k = q_{k-1} exp(-dtau) - (S_k - S_{k-1}) (1 - exp(-dtau)) / dtau,

which stays accurate where I and S nearly cancel (deep, optically thick layers). The radiative heating rate is

    Q_rad = 4 pi sum_b rho kappa_b (J_b - S_b) = 4 pi sum_b rho kappa_b sum_rays w q_b,ray       [erg/cm^3/s]

in optically thin layers and Q_rad = -div F_rad = -4 pi sum_b sum_rays w mu d(q_up - q_dn)/ds in thick layers
(blended per bin with exp(-tau_b / 0.3)); the J - S form is inaccurate when a cell is very optically thick.

Rays: Gauss-Legendre inclinations mu_i (n_mu per hemisphere) x n_phi azimuths; each line family is traversed
upwards and downwards (weights w_i / (2 n_phi) per direction, summing to 1 over the sphere). Inclined rays are
handled by shearing each horizontal plane (periodic, bilinear) so the rays become vertical columns. Boundary
conditions: diffusion (q = -dS/dtau) at the bottom; at the top the incoming intensity of the overlying, unresolved
atmosphere I- = S_top (1 - exp(-tau_top / mu)) with tau_top = kappa rho H (H = P / (rho g), isothermal column).
"""

import math
from typing import Any

import numpy as np


def _log_mean(xp, c0, c1):
    """Mean opacity of an interval with chi exponential in space, (c1 - c0) / ln(c1 / c0) (the arithmetic mean
    overestimates dtau by ~ln(c1/c0)^2 / 12 where the opacity changes steeply between cells)."""
    lr = xp.log(xp.maximum(c1, 1e-300) / xp.maximum(c0, 1e-300))
    small = xp.abs(lr) < 1.0e-4
    return xp.where(small, 0.5 * (c0 + c1) * (1.0 - lr * lr / 12.0), (c1 - c0) / xp.where(small, 1.0, lr))


class RadiativeTransfer3D:
    def __init__(self, xp: Any, nx: int, ny: int, nz: int, dx: float, dy: float, z: np.ndarray,
                 n_mu: int = 2, n_phi: int = 4, geometry: str = "plane-parallel", R1: float = None,
                 n_tangent: int = 8, precision: str = "double", dz: np.ndarray = None):
        """z: cell-centre heights (nz,), increasing upwards, may be non-uniform. geometry: "plane-parallel"
        (straight vertical/inclined rays in the box) or "spherical" (rt_spherical.py: straight rays through a
        spherical shell of radius R1 + z, with n_tangent tangent rays; needs R1). precision: "single" = 32-bit arithmetic inside the
        GPU solvers (gpu_rt.py; the CPU always computes in 64 bit). dz: cell heights (None: from the centres)."""
        if geometry not in ("plane-parallel", "spherical"):
            raise ValueError("geometry must be 'plane-parallel' or 'spherical'")
        self.geometry = geometry
        self._sph = None
        if geometry == "spherical":
            if R1 is None:
                raise ValueError("spherical radiative transfer needs R1")
            from .rt_spherical import SphericalRT
            self._sph = SphericalRT(xp, nx, ny, nz, dx, dy, z, R1, n_mu, n_phi, n_tangent)
        self.xp = xp
        self.nx, self.ny, self.nz = nx, ny, nz
        from .gpu_ops import is_cupy
        self._gpu = is_cupy(xp)
        self.single = self._gpu and precision == "single"
        if self._sph is not None:
            self._sph.single = self.single
        self.hz = xp.asarray(np.diff(np.asarray(z, dtype=np.float64)))[:, None, None]   # (nz-1, 1, 1) centre spacing
        zz = np.asarray(z, dtype=np.float64)
        if dz is None:
            dz = np.gradient(zz)
        self._dz_cell = xp.asarray(np.asarray(dz, dtype=np.float64))                    # column sums (_match_flux)
        self._h0 = float(zz[1] - zz[0])
        self._area_top = self._area_bot = 1.0              # (radius / R1)^2 of the top and the bottom level
        if geometry == "spherical":
            self._area_top, self._area_bot = ((float(R1) + float(zz[-1])) / float(R1)) ** 2, ((float(R1) + float(zz[0])) / float(R1)) ** 2
        self.z2 = xp.asarray(zz[2:] - zz[:-2])[:, None, None]                           # (nz-2, 1, 1)
        # 3-point Lagrange derivative weights at the inner levels (2nd order on the stretched grid, whose neighbouring
        # cells differ by up to ~30%: the plain central difference keeps an O(h2 - h1) error there)
        h1, h2 = np.diff(zz)[:-1], np.diff(zz)[1:]
        self.lw = tuple(xp.asarray(c)[:, None, None] for c in
                        (-h2 / (h1 * (h1 + h2)), (h2 - h1) / (h1 * h2), h1 / (h2 * (h1 + h2))))
        if len(zz) >= 3:                                   # one-sided 3-point at the top
            a1, a2 = zz[-2] - zz[-3], zz[-1] - zz[-2]
            self.lw_top = (a2 / (a1 * (a1 + a2)), -(a1 + a2) / (a1 * a2), (2.0 * a2 + a1) / (a2 * (a1 + a2)))
        self.tau_blend = 0.3
        x, wgt = np.polynomial.legendre.leggauss(n_mu)
        mus = 0.5 * (x + 1.0)          # Gauss-Legendre nodes on [0, 1]
        wmu = 0.5 * wgt                # weights summing to 1 on [0, 1]
        phis = (np.arange(n_phi) + 0.5) * 2.0 * math.pi / n_phi
        fam_mu, fam_w, shifts = [], [], []
        zc = np.asarray(z, dtype=np.float64) - float(z[0])
        for mu, wm in zip(mus, wmu):
            tan_t = math.sqrt(max(1.0 - mu * mu, 0.0)) / mu
            for ph in phis:
                fam_mu.append(mu)
                fam_w.append(wm / (2.0 * n_phi))   # weight of each of the two directions on this line
                shifts.append((zc * tan_t * math.cos(ph) / dx, zc * tan_t * math.sin(ph) / dy))
        self.n_fam = len(fam_mu)
        self.mu = np.asarray(fam_mu)
        self.w = np.asarray(fam_w)
        self.mu_d = xp.asarray(self.mu)[:, None, None, None]   # (n_fam, 1, 1, 1) for (fam, bin, x, y) planes
        self.w_d = xp.asarray(self.w)[:, None, None, None, None]
        self._shifts = shifts          # per family: (x, y) shift of every level [cells] (cpu_numba.CpuRT)
        self._gather = [self._gather_plan(sx, sy) for sx, sy in shifts]
        self._ungather = [self._gather_plan(-sx, -sy) for sx, sy in shifts]
        # GPU: fused kernels (gpu_rt.py) instead of the array code below; set use_fused = False to compare
        self.use_fused = self._gpu
        self._fused = None
        # CPU: multi-core Numba kernels (cpu_numba.py, plane-parallel and spherical rays) instead of the array code
        from .cpu_numba import available
        self.use_cpu_kernels = (not self._gpu) and available()
        self._cpu = None
        self.ray = None                # ray_tables.RayTables: chi and S looked up on the rays (set_ray_tables)

    # ------------------------------------------------------------------ periodic plane shifts (shear)
    def _gather_plan(self, sx: np.ndarray, sy: np.ndarray):
        xp = self.xp
        ix = np.arange(self.nx)
        iy = np.arange(self.ny)
        fx = sx - np.floor(sx)
        fy = sy - np.floor(sy)
        x0 = (ix[None, :] + np.floor(sx)[:, None].astype(np.int64)) % self.nx      # (nz, nx)
        y0 = (iy[None, :] + np.floor(sy)[:, None].astype(np.int64)) % self.ny      # (nz, ny)
        kk = np.arange(self.nz)[:, None, None]
        if self._gpu:   # fused kernel: per-level integer offsets and fractions
            return ("gpu", xp.asarray(np.floor(sx).astype(np.int32)), xp.asarray(np.floor(sy).astype(np.int32)),
                    xp.asarray(fx), xp.asarray(fy))
        return (xp.asarray(kk), xp.asarray(x0[:, :, None]), xp.asarray(((x0 + 1) % self.nx)[:, :, None]),
                xp.asarray(y0[:, None, :]), xp.asarray(((y0 + 1) % self.ny)[:, None, :]),
                xp.asarray(fx[:, None, None]), xp.asarray(fy[:, None, None]))

    def _apply(self, a, plan):
        if isinstance(plan[0], str):
            from .gpu_ops import shear
            return shear(a, *plan[1:])
        kk, x0, x1, y0, y1, fx, fy = plan
        return ((1.0 - fx) * ((1.0 - fy) * a[:, kk, x0, y0] + fy * a[:, kk, x0, y1])
                + fx * ((1.0 - fy) * a[:, kk, x1, y0] + fy * a[:, kk, x1, y1]))

    def _apply_top(self, a2, plan):
        """Shift a top-plane field a2 (..., nx, ny) with the top-plane part of a gather plan."""
        if isinstance(plan[0], str):
            from .gpu_ops import shear
            return shear(a2[..., None, :, :], *plan[1:], kofs=self.nz - 1)[..., 0, :, :]
        kk, x0, x1, y0, y1, fx, fy = plan
        x0t, x1t, y0t, y1t = x0[-1, :, 0], x1[-1, :, 0], y0[-1, 0, :], y1[-1, 0, :]
        fxt, fyt = fx[-1, 0, 0], fy[-1, 0, 0]
        return ((1.0 - fxt) * ((1.0 - fyt) * a2[..., x0t[:, None], y0t[None, :]] + fyt * a2[..., x0t[:, None], y1t[None, :]])
                + fxt * ((1.0 - fyt) * a2[..., x1t[:, None], y0t[None, :]] + fyt * a2[..., x1t[:, None], y1t[None, :]]))

    # ------------------------------------------------------------------ solver
    def set_ray_tables(self, opa: Any, substeps: int = 4) -> None:
        """Look chi and S up on the rays (ray_tables.py) with up to ``substeps`` steps per level interval, in every
        solve() that gets the state of the gas. opa: the run's BinnedOpacity on this backend; None = back to chi and S
        interpolated linearly between the columns."""
        from .ray_tables import RayTables
        self.ray = None if opa is None else RayTables(self.xp, opa, substeps)

    def solve(self, chi: Any, S: Any, tau_top_vert: Any, want_jms: bool = True, gas: Any = None):
        """Return (Q_rad [erg/cm^3/s] (nz,nx,ny), net emergent flux at the top [erg/cm^2/s] (nx,ny), J - S per bin).

        chi: (n_bin, nz, nx, ny) extinction [1/cm] = rho * kappa_b;  S: (n_bin, nz, nx, ny) = B_b(T);
        tau_top_vert: (n_bin, nx, ny) vertical optical depth of the unresolved column above the top cell.
        want_jms = False: the GPU paths return None for J - S and do not allocate it (n_bin x cells).
        gas: (T, P, rho) of the cells, used if set_ray_tables() was called: chi and S on the rays are then looked up
        at the interpolated gas (chi and S here still give the cells' own opacity and emission in the heating).
        The heating is made to agree with the emergent flux (_match_flux).
        """
        Q, flux, jms = self._solve(chi, S, tau_top_vert, want_jms, gas)
        return self._match_flux(Q, flux, chi, S), flux, jms

    MATCH_MAX = 0.05                # largest relative change of Q made by _match_flux

    def _match_flux(self, Q: Any, flux: Any, chi: Any, S: Any):
        """Q with its horizontally averaged column sum equal to F_bottom - F_top (R_top / R1)^2: the energy the gas loses
        is then the one that Teff is measured from. Q is evaluated at the cell centres, and across the cooling peak
        (chi changes by a factor ~2 per cell) its sum over the cells was 0.8-1.4% larger than the flux that leaves (Teff
        3-4 permille too low; until 2026-12-25). Every cell's Q changes by the same fraction of |Q|, limited to
        MATCH_MAX. F_bottom: the solver's diffusion condition; where it carries much of the flux (a box in a radiative
        zone) its error would enter, so the correction fades out as 1 - F_bottom / F_top."""
        xp = self.xp
        q_mean = xp.sum(self._dz_cell * xp.mean(Q, axis=(1, 2)))
        q_abs = xp.sum(self._dz_cell * xp.mean(xp.abs(Q), axis=(1, 2)))
        f_top = xp.mean(flux) * self._area_top
        dtau0 = 0.5 * (chi[:, 0] + chi[:, 1]) * self._h0
        f_bot = 4.0 * math.pi / 3.0 * self._area_bot * xp.sum(xp.mean((S[:, 0] - S[:, 1]) / xp.maximum(dtau0, 1.0), axis=(1, 2)))
        fade = xp.clip(1.0 - xp.abs(f_bot) / xp.maximum(xp.abs(f_top), 1.0e-300), 0.0, 1.0)
        eps = xp.clip((f_bot - f_top - q_mean) / xp.maximum(q_abs, 1.0e-300), -self.MATCH_MAX, self.MATCH_MAX) * fade
        return Q + eps * xp.abs(Q)

    def _solve(self, chi: Any, S: Any, tau_top_vert: Any, want_jms: bool = True, gas: Any = None):
        ray = None
        if self.ray is not None and gas is not None:
            ray = self.ray.set_state(*gas, chi, tau_top_vert)
        if self.use_cpu_kernels:
            if self._cpu is None:
                from .cpu_numba import CpuRT
                self._cpu = CpuRT(self)
            return self._cpu.solve(chi, S, tau_top_vert, want_jms, ray)
        if self._sph is not None:
            return self._sph.solve(chi, S, tau_top_vert, want_jms, ray)
        if self.use_fused:
            if self._fused is None:
                from .gpu_rt import FusedRT
                self._fused = FusedRT(self, self.single)
            return self._fused.solve(chi, S, tau_top_vert, want_jms, ray)
        xp = self.xp
        nz = self.nz
        if ray is not None:                                      # tables looked up on the rays (ray_tables.py)
            L = xp.stack([ray.LT, ray.LP, ray.LR])
            pts = [ray.point(*self._apply(L, g)) for g in self._gather]
            S_s = xp.stack([p[5] for p in pts])                                  # (n_fam, n_bin, nz, nx, ny)
            tt_s = xp.stack([xp.exp(p[3][:, -1]) * self._apply_top(ray.H[None], g) for p, g in zip(pts, self._gather)])
            lo, hi = slice(None, -1), slice(1, None)
            cut = lambda p, c: tuple(q[c] for q in p[:3]) + tuple(q[:, c] for q in p[3:])
            iv = [ray.compose(cut(p, lo), cut(p, hi), 0.0, self.hz / float(m)) for p, m in zip(pts, self.mu)]
            e, a_up, a_dn, dtau = (xp.stack([v[i] for v in iv]) for i in range(4))
            del pts, iv
        else:
            chi_s = xp.stack([self._apply(chi, g) for g in self._gather])           # (n_fam, n_bin, nz, nx, ny)
            S_s = xp.stack([self._apply(S, g) for g in self._gather])
            tt_s = xp.stack([self._apply_top(tau_top_vert, g) for g in self._gather])  # (n_fam, n_bin, nx, ny)
            dtau = _log_mean(xp, chi_s[:, :, :-1], chi_s[:, :, 1:]) * (self.hz / self.mu_d[..., None])  # (fam, bin, nz-1, x, y)
            e = xp.exp(-dtau)
            phi = xp.where(dtau > 1.0e-6, -xp.expm1(-dtau) / xp.maximum(dtau, 1.0e-300), 1.0 - 0.5 * dtau)
            a_up = a_dn = (S_s[:, :, 1:] - S_s[:, :, :-1]) * phi
        q_up = xp.empty_like(S_s)
        q_dn = xp.empty_like(S_s)
        # diffusion at the bottom, dS/dtau over at least unit optical depth and I_up >= 0 (-dS/dtau alone diverged
        # where the bottom interval is optically thin: a thin bin or a shallow box; until 2026-12-21)
        q_up[:, :, 0] = xp.maximum(-(S_s[:, :, 1] - S_s[:, :, 0]) / xp.maximum(dtau[:, :, 0], 1.0), -S_s[:, :, 0])
        for k in range(1, nz):
            q_up[:, :, k] = q_up[:, :, k - 1] * e[:, :, k - 1] - a_up[:, :, k - 1]
        ext = xp.exp(-tt_s / self.mu_d)
        q_dn[:, :, nz - 1] = -S_s[:, :, nz - 1] * ext                             # I- = S_top (1 - exp(-tau_top/mu))
        for k in range(nz - 2, -1, -1):
            q_dn[:, :, k] = q_dn[:, :, k + 1] * e[:, :, k] + a_dn[:, :, k]
        qsum = q_up + q_dn
        qdif = q_up - q_dn                                     # I_up - I_dn (S cancels on the shared column)
        # column derivative d(q_up - q_dn)/dz: 3-point Lagrange (2nd order on the stretched grid); at the top
        # one-sided 3-point; at the bottom that of the level above (the diffusion condition makes q_up[1] = q_up[0]
        # in thick layers, so the one-sided difference kept only half of div F in the bottom cell)
        dqd = xp.empty_like(qdif)
        c0, c1, c2 = self.lw
        dqd[:, :, 1:-1] = c0 * qdif[:, :, :-2] + c1 * qdif[:, :, 1:-1] + c2 * qdif[:, :, 2:]
        dqd[:, :, 0] = dqd[:, :, 1]
        t0, t1, t2 = self.lw_top
        dqd[:, :, -1] = t0 * qdif[:, :, -3] + t1 * qdif[:, :, -2] + t2 * qdif[:, :, -1]
        jms = xp.zeros_like(S)                                                     # J - S per bin, original grid
        divF = xp.zeros_like(S)                                                    # div F_b / (4 pi)
        for f, g in enumerate(self._ungather):
            jms += self.w[f] * self._apply(qsum[f], g)
            divF += (self.w[f] * self.mu[f]) * self._apply(dqd[f], g)
        # Q_b = 4 pi chi_b (J_b - S_b) where the bin is optically thin; Q_b = -div F_b where it is thick. Both are
        # exact for the exact intensity, but with linear S and dtau_cell >> 1 the J - S form is wrong by a factor
        # ~dtau_cell, while the flux divergence stays accurate (cf. Voegler et al. 2004).
        tau_v = xp.empty_like(chi)                                                 # vertical tau_b from the top
        tau_v[:, -1] = tau_top_vert
        dtv = 0.5 * (chi[:, 1:] + chi[:, :-1]) * self.hz
        tau_v[:, :-1] = tau_top_vert[:, None] + xp.cumsum(dtv[:, ::-1], axis=1)[:, ::-1]
        wJ = xp.exp(-tau_v / self.tau_blend)
        Q = 4.0 * math.pi * xp.sum(wJ * chi * jms - (1.0 - wJ) * divF, axis=0)
        # net emergent flux through the top: outgoing I+ = q_up + S, incoming I- = S (1 - ext)
        I_out = q_up[:, :, nz - 1] + S_s[:, :, nz - 1]
        I_in = S_s[:, :, nz - 1] * (1.0 - ext)
        flux_s = 4.0 * math.pi * xp.sum(self.mu_d * (I_out - I_in), axis=1)         # (fam, x, y), per direction
        flux = xp.zeros((self.nx, self.ny))
        for f, g in enumerate(self._ungather):
            flux += self.w[f] * self._apply_top(flux_s[f], g)
        return Q, flux, jms

    def vertical_intensity(self, chi: Any, S: Any, tau_top_vert: Any, gas: Any = None):
        """Emergent intensity I(mu = 1) at the top summed over bins [erg/s/cm^2/sr] (nx, ny) - for images. gas: (T, P,
        rho), used as in solve() if set_ray_tables() was called."""
        xp = self.xp
        if self.ray is not None and gas is not None:
            from .backend import to_numpy
            from .viz_extra import _oblique_intensities_dev
            ray = self.ray.set_state(*gas, chi, tau_top_vert)
            hz = np.asarray(to_numpy(self.hz), dtype=np.float64).reshape(-1)
            zz = np.concatenate([[0.0], np.cumsum(hz)])            # a vertical ray: no horizontal shifts (dx, dy unused)
            return xp.asarray(_oblique_intensities_dev(xp, chi, S, tau_top_vert, zz, 1.0, 1.0, np.ones(1), ray=ray)[0])
        if self._gpu:       # one thread per column (gpu_rt.rt_vint): no (n_bin, cells) temporaries
            from .gpu_rt import _launch, _module
            chi_c = xp.ascontiguousarray(chi, dtype=xp.float64)
            S_c = xp.ascontiguousarray(S, dtype=xp.float64)
            out = xp.empty((self.nx, self.ny), dtype=xp.float64)
            _launch(_module().get_function("rt_vint"), self.nx * self.ny,
                    (chi_c, S_c, xp.ascontiguousarray(self.hz.reshape(-1)),
                     xp.ascontiguousarray(tau_top_vert, dtype=xp.float64), out, np.int32(chi_c.shape[0]),
                     np.int32(self.nz), np.int32(self.nx), np.int32(self.ny)))
            return out
        dtau = _log_mean(xp, chi[:, :-1], chi[:, 1:]) * self.hz        # as the GPU 'interval' (chi exponential)
        e = xp.exp(-dtau)
        phi = xp.where(dtau > 1.0e-6, -xp.expm1(-dtau) / xp.maximum(dtau, 1.0e-300), 1.0 - 0.5 * dtau)
        dS = S[:, 1:] - S[:, :-1]
        q = xp.maximum(-dS[:, 0] / xp.maximum(dtau[:, 0], 1.0), -S[:, 0])        # bottom as in solve()
        for k in range(1, self.nz):
            q = q * e[:, k - 1] - dS[:, k - 1] * phi[:, k - 1]
        # through the isothermal column above the top (tau_top): I = S_top + q exp(-tau_top) (it was left out)
        return xp.sum(q * xp.exp(-tau_top_vert) + S[:, -1], axis=0)
