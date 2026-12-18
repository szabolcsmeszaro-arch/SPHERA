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


class RadiativeTransfer3D:
    def __init__(self, xp: Any, nx: int, ny: int, nz: int, dx: float, dy: float, z: np.ndarray,
                 n_mu: int = 2, n_phi: int = 4, geometry: str = "plane-parallel", R1: float = None,
                 n_tangent: int = 8):
        """z: cell-centre heights (nz,), increasing upwards, may be non-uniform. geometry: "plane-parallel"
        (straight vertical/inclined rays in the box) or "spherical" (rt_spherical.py: straight rays through a
        spherical shell of radius R1 + z, with n_tangent tangent rays; needs R1)."""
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
        self.hz = xp.asarray(np.diff(np.asarray(z, dtype=np.float64)))[:, None, None]   # (nz-1, 1, 1) centre spacing
        zz = np.asarray(z, dtype=np.float64)
        self.z2 = xp.asarray(zz[2:] - zz[:-2])[:, None, None]                           # (nz-2, 1, 1)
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
        self._gather = [self._gather_plan(sx, sy) for sx, sy in shifts]
        self._ungather = [self._gather_plan(-sx, -sy) for sx, sy in shifts]
        # GPU: fused kernels (gpu_rt.py) instead of the array code below; set use_fused = False to compare
        self.use_fused = self._gpu
        self._fused = None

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
    def solve(self, chi: Any, S: Any, tau_top_vert: Any):
        """Return (Q_rad [erg/cm^3/s] (nz,nx,ny), net emergent flux at the top [erg/cm^2/s] (nx,ny), J - S per bin).

        chi: (n_bin, nz, nx, ny) extinction [1/cm] = rho * kappa_b;  S: (n_bin, nz, nx, ny) = B_b(T);
        tau_top_vert: (n_bin, nx, ny) vertical optical depth of the unresolved column above the top cell.
        """
        if self._sph is not None:
            return self._sph.solve(chi, S, tau_top_vert)
        if self.use_fused:
            if self._fused is None:
                from .gpu_rt import FusedRT
                self._fused = FusedRT(self)
            return self._fused.solve(chi, S, tau_top_vert)
        xp = self.xp
        nz = self.nz
        chi_s = xp.stack([self._apply(chi, g) for g in self._gather])           # (n_fam, n_bin, nz, nx, ny)
        S_s = xp.stack([self._apply(S, g) for g in self._gather])
        tt_s = xp.stack([self._apply_top(tau_top_vert, g) for g in self._gather])  # (n_fam, n_bin, nx, ny)
        dtau = 0.5 * (chi_s[:, :, 1:] + chi_s[:, :, :-1]) * (self.hz / self.mu_d[..., None])  # (fam, bin, nz-1, x, y)
        e = xp.exp(-dtau)
        phi = xp.where(dtau > 1.0e-6, -xp.expm1(-dtau) / xp.maximum(dtau, 1.0e-300), 1.0 - 0.5 * dtau)
        dS = S_s[:, :, 1:] - S_s[:, :, :-1]
        q_up = xp.empty_like(S_s)
        q_dn = xp.empty_like(S_s)
        q_up[:, :, 0] = -dS[:, :, 0] / xp.maximum(dtau[:, :, 0], 1.0e-300)       # diffusion at the bottom
        for k in range(1, nz):
            q_up[:, :, k] = q_up[:, :, k - 1] * e[:, :, k - 1] - dS[:, :, k - 1] * phi[:, :, k - 1]
        ext = xp.exp(-tt_s / self.mu_d)
        q_dn[:, :, nz - 1] = -S_s[:, :, nz - 1] * ext                             # I- = S_top (1 - exp(-tau_top/mu))
        for k in range(nz - 2, -1, -1):
            q_dn[:, :, k] = q_dn[:, :, k + 1] * e[:, :, k] + dS[:, :, k] * phi[:, :, k]
        qsum = q_up + q_dn
        qdif = q_up - q_dn                                     # I_up - I_dn (S cancels on the shared column)
        # column derivative d(q_up - q_dn)/dz (2nd order on the stretched grid; one-sided at the ends)
        dqd = xp.empty_like(qdif)
        dqd[:, :, 1:-1] = (qdif[:, :, 2:] - qdif[:, :, :-2]) / self.z2
        dqd[:, :, 0] = (qdif[:, :, 1] - qdif[:, :, 0]) / self.hz[0]
        dqd[:, :, -1] = (qdif[:, :, -1] - qdif[:, :, -2]) / self.hz[-1]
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

    def vertical_intensity(self, chi: Any, S: Any, tau_top_vert: Any):
        """Emergent intensity I(mu = 1) at the top summed over bins [erg/s/cm^2/sr] (nx, ny) - for images."""
        xp = self.xp
        dtau = 0.5 * (chi[:, 1:] + chi[:, :-1]) * self.hz
        e = xp.exp(-dtau)
        phi = xp.where(dtau > 1.0e-6, -xp.expm1(-dtau) / xp.maximum(dtau, 1.0e-300), 1.0 - 0.5 * dtau)
        dS = S[:, 1:] - S[:, :-1]
        q = -dS[:, 0] / xp.maximum(dtau[:, 0], 1.0e-300)
        for k in range(1, self.nz):
            q = q * e[:, k - 1] - dS[:, k - 1] * phi[:, k - 1]
        return xp.sum(q + S[:, -1], axis=0)
