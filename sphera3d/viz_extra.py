"""Additional time-evolving 3D diagnostic movies for SPHERA-3D (box-in-a-star & star-in-a-box):

1. Optical-depth tomography (T and v_z/v_r on four constant log10 tau_Ross surfaces; Mollweide maps for global)
2. 3D cutaway (box or spherical octant cutaway with log T interior, tau_Ross = 1 contour) + 3D tau_Ross = 1 relief
3. Time-height / time-radius (Hovmöller) wave, convective flux/luminosity, and radial-oscillation evolution
4. 2D T - log10(tau_Ross) phase-space column density with upflow/downflow (outflow/inflow) split
5. Center-to-limb darkening & oblique granulation views (box-in-a-star)
6. Shocks, Mach number, intergranular vorticity & turbulent pressure (box-in-a-star)
7. Granulation power spectra, convective scale vs. depth & upflow/downflow statistics (box-in-a-star)
8. Radiative cooling/heating engine, specific entropy plumes & electron-density ionization front (box-in-a-star)
"""

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LogNorm, PowerNorm, SymLogNorm, TwoSlopeNorm  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from .viz import (  # noqa: E402
    MM,
    _DARK_THEME,
    _canvas,
    _log_T_ticks,
    _rc_theme,
    _title,
)

TOMO_LEVELS: Tuple[Tuple[float, str], ...] = (
    (-2.0, "Upper photosphere\n(reverse granulation)"),
    (0.0, "Optical surface\n(normal granulation)"),
    (1.0, "Sub-photosphere\n(hot cells, cool cracks)"),
    (3.0, "Deep convection zone\n(merging plumes)"),
)

TOMO_LEVELS_GLOBAL: Tuple[Tuple[float, str], ...] = (
    (-2.0, "Extended atmosphere\n(shocks & outer layers)"),
    (0.0, "Optical photosphere\n(giant convective cells)"),
    (1.0, "Sub-photosphere\n(superadiabatic layer)"),
    (3.0, "Deep convective envelope\n(rising plumes & downdrafts)"),
)


def _sym_limit(a, q: float, floor: float) -> float:
    """Symmetric colour limit: the q-th percentile of |a| over its finite values, at least floor (floor alone when
    fewer than 4 values are finite: a tau level no column reaches is all NaN, and max(nan, floor) is nan in Python,
    which crashed imshow / pcolormesh; until 2026-12-21)."""
    v = np.abs(np.asarray(a, dtype=np.float64))
    v = v[np.isfinite(v)]
    return max(float(np.percentile(v, q)), floor) if v.size >= 4 else floor


def _fast_poly3d_class():
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d import art3d, proj3d

    class FastPoly3D(art3d.Poly3DCollection):
        """Poly3DCollection of equal-length polygons with fixed colours, projected and depth-sorted as arrays (the
        order and z-order value of Poly3DCollection.do_3d_projection with zsort 'average')."""

        def __init__(self, quads, **kwargs):
            self._quads = np.asarray(quads, dtype=np.float64)
            super().__init__(self._quads, **kwargs)

        def do_3d_projection(self):
            q = self._quads
            n, m = q.shape[0], q.shape[1]
            if n == 0:
                self._facecolors2d = np.empty((0, 4))
                self._edgecolors2d = np.empty((0, 4))
                PolyCollection.set_verts(self, [], self._closed)
                return np.nan
            vec = np.vstack([q.reshape(-1, 3).T, np.ones((1, n * m))])
            tx, ty, tz = proj3d._proj_transform_vec(vec, self.axes.M)
            tx, ty, tz = (np.asarray(a).reshape(n, m) for a in (tx, ty, tz))
            order = np.argsort(-tz.mean(axis=1), kind="stable")    # furthest first, ties in the given order
            PolyCollection.set_verts(self, np.stack([tx[order], ty[order]], axis=-1), self._closed)
            fc, ec = self._facecolor3d, self._edgecolor3d
            self._facecolors2d = fc[order] if len(fc) == n else fc
            self._edgecolors2d = ec[order] if len(ec) == n else ec
            return float(np.min(tz))

    return FastPoly3D


class _LazyFastPoly3D:
    """The Poly3DCollection subclass, created on first use (mplot3d is imported only when a 3D plot is drawn)."""
    cls = None

    def __call__(self, *args, **kwargs):
        if _LazyFastPoly3D.cls is None:
            _LazyFastPoly3D.cls = _fast_poly3d_class()
        return _LazyFastPoly3D.cls(*args, **kwargs)


_FastPoly3D = _LazyFastPoly3D()


def _fast_surface(ax, X, Y, Z, rgba, shade: bool = False, **kwargs):
    """ax.plot_surface(X, Y, Z, facecolors=rgba, rstride=1, cstride=1, shade=shade, antialiased=False), drawn the
    same way (the same quads, face colours, edges in the face colour, matplotlib's default light for shade) but
    built, projected and depth-sorted with whole-array operations: matplotlib 3.10 builds the quads of a surface
    with facecolors and projects and sorts every polygon of a Poly3DCollection in Python loops, ~7-10 s for the
    four 160 x 160 surfaces of a cutaway frame, more than the GPU needed between two frames of a 64^3 run (the run
    then waited for the drawing processes; until 2026-12-21). rgba: (n0 - 1, n1 - 1, 4) colours of the cells;
    kwargs (e.g. zorder) go to the collection."""
    from matplotlib import cbook
    from mpl_toolkits.mplot3d import art3d

    quads = np.stack([cbook._array_patch_perimeters(np.asarray(a, dtype=np.float64), 1, 1) for a in (X, Y, Z)],
                     axis=-1)                                     # (n_cells, 4, 3), the order plot_surface uses
    fc = np.asarray(rgba, dtype=np.float64).reshape(-1, 4)
    ok = np.all(np.isfinite(quads), axis=(1, 2))                  # plot_surface drops non-finite polygons too
    if not ok.all():
        quads, fc = quads[ok], fc[ok]
    if shade:
        fc = art3d._shade_colors(fc, art3d._generate_normals(quads))
    had_data = ax.has_data()
    col = _FastPoly3D(quads, facecolors=fc, edgecolors=fc, antialiased=False, **kwargs)
    ax.add_collection(col)
    ax.auto_scale_xyz(X, Y, Z, had_data)
    return col


def _fast_planar3d_class():
    from matplotlib import patches as mpatches
    from mpl_toolkits.mplot3d import proj3d

    class FastPlanar3D(mpatches.Patch):
        """Perspective-exact rasterized planar face inside an Axes3D.

        Maps display pixels directly to physical (u, v) coordinates on the plane using the exact 3x3 homography
        extracted from ``axes.M`` (exact for both perspective and orthographic projection), then bilinearly samples
        the vertex RGBA texture in NumPy and blits a single image via ``renderer.draw_image``. Replaces tens of
        thousands of Poly3DCollection quads on flat box faces with a ~4 ms array pass at full pixel sharpness."""

        def __init__(self, u_axis: int, u_coords: np.ndarray, v_axis: int, v_coords: np.ndarray,
                     c_axis: int, c_val: float, rgba: np.ndarray, **kwargs):
            super().__init__(**kwargs)
            self._u_axis = int(u_axis)
            self._v_axis = int(v_axis)
            self._c_axis = int(c_axis)
            self._c_val = float(c_val)
            self._u = np.ascontiguousarray(u_coords, dtype=np.float64)
            self._v = np.ascontiguousarray(v_coords, dtype=np.float64)
            self._u_idx = np.arange(len(self._u), dtype=np.float64)
            self._v_idx = np.arange(len(self._v), dtype=np.float64)
            self._u_unif = bool(len(self._u) <= 2 or np.allclose(
                np.diff(self._u), (self._u[-1] - self._u[0]) / max(len(self._u) - 1, 1), rtol=1e-6, atol=1e-12))
            self._v_unif = bool(len(self._v) <= 2 or np.allclose(
                np.diff(self._v), (self._v[-1] - self._v[0]) / max(len(self._v) - 1, 1), rtol=1e-6, atol=1e-12))
            self._rgb = np.ascontiguousarray(np.asarray(rgba, dtype=np.float64)[..., :3] * 255.0)
            self._corners = np.empty((4, 3), dtype=np.float64)
            for idx, (uu, vv) in enumerate(((self._u[0], self._v[0]), (self._u[-1], self._v[0]),
                                            (self._u[0], self._v[-1]), (self._u[-1], self._v[-1]))):
                self._corners[idx, self._u_axis] = uu
                self._corners[idx, self._v_axis] = vv
                self._corners[idx, self._c_axis] = self._c_val
            self._proj_xy = None

        def get_path(self):
            from matplotlib.path import Path
            return Path(np.empty((0, 2)))

        def do_3d_projection(self):
            tx, ty, tz = proj3d.proj_transform(
                self._corners[:, 0], self._corners[:, 1], self._corners[:, 2], self.axes.M)
            self._proj_xy = np.column_stack([tx, ty])
            return float(np.min(tz))

        def draw(self, renderer):
            if not self.get_visible() or self._proj_xy is None:
                return
            M = np.asarray(self.axes.M, dtype=np.float64)
            rows = (0, 1, 3)
            H = np.empty((3, 3), dtype=np.float64)
            H[:, 0] = M[rows, self._u_axis]
            H[:, 1] = M[rows, self._v_axis]
            H[:, 2] = M[rows, self._c_axis] * self._c_val + M[rows, 3]
            try:
                H_inv = np.linalg.inv(H)
            except np.linalg.LinAlgError:
                return

            disp = self.axes.transData.transform(self._proj_xy)
            bbox = self.axes.bbox
            px0 = max(int(math.floor(float(np.min(disp[:, 0])))) - 1, int(math.floor(bbox.x0)))
            px1 = min(int(math.ceil(float(np.max(disp[:, 0])))) + 1, int(math.ceil(bbox.x1)))
            py0 = max(int(math.floor(float(np.min(disp[:, 1])))) - 1, int(math.floor(bbox.y0)))
            py1 = min(int(math.ceil(float(np.max(disp[:, 1])))) + 1, int(math.ceil(bbox.y1)))
            if px1 <= px0 or py1 <= py0:
                return

            # Pixel centers -> 2D axes data coordinates (exact affine inverse of transData)
            inv_td = self.axes.transData.inverted()
            x_d = inv_td.transform(np.column_stack([np.arange(px0, px1, dtype=np.float64) + 0.5,
                                                    np.full(px1 - px0, float(py0) + 0.5)]))[:, 0]
            y_d = inv_td.transform(np.column_stack([np.full(py1 - py0, float(px0) + 0.5),
                                                    np.arange(py0, py1, dtype=np.float64) + 0.5]))[:, 1]

            # Exact perspective inverse homography: (x_d, y_d, 1) -> (u_phys, v_phys)
            wx = H_inv[2, 0] * x_d[None, :] + (H_inv[2, 1] * y_d[:, None] + H_inv[2, 2])
            ok_w = np.abs(wx) > 1e-15
            inv_w = np.where(ok_w, 1.0 / np.where(ok_w, wx, 1.0), 0.0)
            u_p = (H_inv[0, 0] * x_d[None, :] + (H_inv[0, 1] * y_d[:, None] + H_inv[0, 2])) * inv_w
            v_p = (H_inv[1, 0] * x_d[None, :] + (H_inv[1, 1] * y_d[:, None] + H_inv[1, 2])) * inv_w

            u0, u1 = float(self._u[0]), float(self._u[-1])
            v0, v1 = float(self._v[0]), float(self._v[-1])
            u_lo, u_hi = (u0, u1) if u0 <= u1 else (u1, u0)
            v_lo, v_hi = (v0, v1) if v0 <= v1 else (v1, v0)
            # Tiny relative tolerance so shared edges between adjacent box walls have zero 1-pixel gaps
            eu = 1e-6 * max(u_hi - u_lo, 1.0)
            ev = 1e-6 * max(v_hi - v_lo, 1.0)
            inside = ok_w & (u_p >= u_lo - eu) & (u_p <= u_hi + eu) & (v_p >= v_lo - ev) & (v_p <= v_hi + ev)
            if not np.any(inside):
                return

            u_in = np.clip(u_p[inside], u_lo, u_hi)
            v_in = np.clip(v_p[inside], v_lo, v_hi)
            nu, nv = len(self._u), len(self._v)
            if self._u_unif:
                fu = (u_in - u0) * ((nu - 1) / max(u1 - u0, 1e-300))
            elif u0 <= u1:
                fu = np.interp(u_in, self._u, self._u_idx)
            else:
                fu = (nu - 1) - np.interp(u_in, self._u[::-1], self._u_idx)
            if self._v_unif:
                fv = (v_in - v0) * ((nv - 1) / max(v1 - v0, 1e-300))
            elif v0 <= v1:
                fv = np.interp(v_in, self._v, self._v_idx)
            else:
                fv = (nv - 1) - np.interp(v_in, self._v[::-1], self._v_idx)

            iu = np.clip(np.floor(fu).astype(np.int64), 0, max(nu - 2, 0))
            iv = np.clip(np.floor(fv).astype(np.int64), 0, max(nv - 2, 0))
            du = (fu - iu)[:, None]
            dv = (fv - iv)[:, None]
            iu1 = np.minimum(iu + 1, nu - 1)
            iv1 = np.minimum(iv + 1, nv - 1)
            rgb = self._rgb
            c_in = ((1.0 - du) * ((1.0 - dv) * rgb[iu, iv] + dv * rgb[iu, iv1])
                    + du * ((1.0 - dv) * rgb[iu1, iv] + dv * rgb[iu1, iv1]))

            img = np.zeros((py1 - py0, px1 - px0, 4), dtype=np.uint8)
            img[inside, :3] = np.clip(c_in + 0.5, 0.0, 255.0).astype(np.uint8)
            img[inside, 3] = 255

            gc = renderer.new_gc()
            gc.set_clip_rectangle(bbox)
            renderer.draw_image(gc, px0, py0, img)
            gc.restore()

    return FastPlanar3D


class _LazyFastPlanar3D:
    cls = None

    def __call__(self, *args, **kwargs):
        if _LazyFastPlanar3D.cls is None:
            _LazyFastPlanar3D.cls = _fast_planar3d_class()
        return _LazyFastPlanar3D.cls(*args, **kwargs)


_FastPlanar3D = _LazyFastPlanar3D()


def _fast_planar_surface(ax, u_axis: int, u_coords: np.ndarray, v_axis: int, v_coords: np.ndarray,
                         c_axis: int, c_val: float, rgba: np.ndarray, **kwargs):
    """Add an exact perspective-mapped planar face to an Axes3D (same visual output as _fast_surface on a flat
    rectangle, without generating tens of thousands of Poly3DCollection quads)."""
    had_data = ax.has_data()
    art = _FastPlanar3D(u_axis, u_coords, v_axis, v_coords, c_axis, c_val, rgba, **kwargs)
    ax.add_patch(art)
    ax.auto_scale_xyz(art._corners[:, 0], art._corners[:, 1], art._corners[:, 2], had_data)
    return art


def _face_avg(a: np.ndarray) -> np.ndarray:
    """Average vertex values onto (M - 1, N - 1) quad centers so Matplotlib facecolors align smoothly."""
    return 0.25 * (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:])


def _resize_smooth(a: np.ndarray, n_out: int, sigma: float = 0.0,
                   periodic_0: bool = False, periodic_1: bool = False) -> np.ndarray:
    """Visual-only Gaussian smoothing + bicubic spline resampling onto an (n_out, n_out) mesh."""
    from scipy.ndimage import gaussian_filter, zoom

    a = np.asarray(a, dtype=np.float64)
    if a.shape[0] < 4 or a.shape[1] < 4:
        return _resize_2d(a, n_out, n_out)
    if sigma > 0.0:
        m0 = "wrap" if periodic_0 else "nearest"
        m1 = "wrap" if periodic_1 else "nearest"
        a = gaussian_filter(a, sigma=sigma, mode=(m0, m1))
    return zoom(a, (n_out / a.shape[0], n_out / a.shape[1]), order=3, mode="nearest")


def _resize_2d(a: np.ndarray, ny_out: int, nx_out: int) -> np.ndarray:
    """Fast pure-NumPy bilinear resampling of a 2D array to (ny_out, nx_out)."""
    a = np.asarray(a, dtype=np.float64)
    ny_in, nx_in = a.shape
    if (ny_in, nx_in) == (ny_out, nx_out) or ny_in < 2 or nx_in < 2:
        return a.copy()
    uy = np.linspace(0.0, ny_in - 1.0, ny_out)
    ux = np.linspace(0.0, nx_in - 1.0, nx_out)
    iy = np.clip(np.floor(uy).astype(np.int64), 0, ny_in - 2)
    ix = np.clip(np.floor(ux).astype(np.int64), 0, nx_in - 2)
    fy = uy - iy
    fx = ux - ix
    ay = (1.0 - fy[:, None]) * a[iy, :] + fy[:, None] * a[iy + 1, :]
    return (1.0 - fx[None, :]) * ay[:, ix] + fx[None, :] * ay[:, ix + 1]


def _slice_on_tau_dev(xp, lt3d, field3d, L: float):
    """Interpolate a 3D array (nz, nx, ny) onto the constant log10(tau_Ross) = L surface on backend xp."""
    nz = lt3d.shape[0]
    cnt = xp.sum(lt3d > L, axis=0)
    k = xp.clip(cnt - 1, 0, nz - 2)
    l0 = xp.take_along_axis(lt3d, k[None], axis=0)[0]
    l1 = xp.take_along_axis(lt3d, (k + 1)[None], axis=0)[0]
    f0 = xp.take_along_axis(field3d, k[None], axis=0)[0]
    f1 = xp.take_along_axis(field3d, (k + 1)[None], axis=0)[0]
    denom = xp.where(l0 - l1 != 0.0, l0 - l1, 1.0)
    w = xp.clip((l0 - L) / denom, 0.0, 1.0)
    reached = (cnt >= 1) & (cnt <= nz - 1)      # columns that do not reach L: NaN (were clamped to the end cells)
    return xp.where(reached, f0 + w * (f1 - f0), xp.nan)


def _z_on_tau_dev(xp, lt3d, z_d, L: float):
    """Interpolate 1D height z_d (nz,) onto the constant log10(tau_Ross) = L surface on backend xp."""
    nz = lt3d.shape[0]
    cnt = xp.sum(lt3d > L, axis=0)
    k = xp.clip(cnt - 1, 0, nz - 2)
    l0 = xp.take_along_axis(lt3d, k[None], axis=0)[0]
    l1 = xp.take_along_axis(lt3d, (k + 1)[None], axis=0)[0]
    denom = xp.where(l0 - l1 != 0.0, l0 - l1, 1.0)
    w = xp.clip((l0 - L) / denom, 0.0, 1.0)
    z0 = z_d[k]
    reached = (cnt >= 1) & (cnt <= nz - 1)      # columns that do not reach L: NaN (were clamped to the end cells)
    return xp.where(reached, z0 + w * (z_d[k + 1] - z0), xp.nan)


def phase_bounds_from_ref(ref, global_mode: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fixed (lt_grid, T_bins, ref_lt, ref_T) for the T - log tau phase movie so axes never flicker across frames."""
    o = np.argsort(np.asarray(ref.log_tau_ross, dtype=np.float64))
    ref_lt = np.asarray(ref.log_tau_ross, dtype=np.float64)[o]
    ref_T = np.asarray(ref.T, dtype=np.float64)[o]
    lt_lo = max(float(ref_lt[0]), -4.5)
    lt_hi = min(max(float(ref_lt[-1]) + 0.5, 2.0), 2.5)
    if lt_hi <= lt_lo + 0.5:
        lt_lo, lt_hi = -4.5, 2.5
    lt_grid = np.linspace(lt_lo, lt_hi, 150)
    T_on = np.interp(lt_grid, ref_lt, ref_T)
    lo_fac, hi_fac = (0.62, 1.50) if global_mode else (0.72, 1.32)
    T_lo = max(float(np.min(T_on)) * lo_fac, 500.0)
    T_hi = max(float(np.max(T_on)) * hi_fac, T_lo * 1.5)
    T_bins = np.linspace(T_lo, T_hi, 170)
    return lt_grid, T_bins, ref_lt, ref_T


CLV_MUS_CURVE: Tuple[float, ...] = (1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.20, 0.12)
CLV_MUS_IMG: Tuple[float, ...] = (1.0, 0.70, 0.40, 0.20)


def clv_1d_reference(ref, mus: Sequence[float] = CLV_MUS_CURVE) -> np.ndarray:
    """Bolometric 1D center-to-limb darkening curve I(mu) / I(1) from the 1D reference model."""
    o = np.argsort(np.asarray(ref.log_tau_ross, dtype=np.float64))
    tau_r = 10.0 ** np.asarray(ref.log_tau_ross, dtype=np.float64)[o]
    B_r = 5.670374419e-5 / math.pi * np.asarray(ref.T, dtype=np.float64)[o] ** 4
    dt = np.diff(tau_r)
    t_mid = 0.5 * (tau_r[:-1] + tau_r[1:])
    b_mid = 0.5 * (B_r[:-1] + B_r[1:])
    out = np.array([float(np.sum(b_mid * np.exp(-t_mid / m) * (dt / m))) for m in mus], dtype=np.float64)
    return out / max(out[0], 1e-300)


def _shift_plane_dev(xp, arr, sx: float, sy: float):
    """Periodic bilinear horizontal shift of a (..., nx, ny) array on backend xp by (sx, sy) cells."""
    nx, ny = arr.shape[-2], arr.shape[-1]
    ix = (xp.arange(nx, dtype=xp.float64) + sx) % nx
    iy = (xp.arange(ny, dtype=xp.float64) + sy) % ny
    i0 = xp.floor(ix).astype(xp.int64)
    j0 = xp.floor(iy).astype(xp.int64)
    i1 = (i0 + 1) % nx
    j1 = (j0 + 1) % ny
    fx = (ix - i0)[:, None]
    fy = (iy - j0)[None, :]
    w00, w10, w01, w11 = (1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy
    return (w00 * arr[..., i0[:, None], j0[None, :]]
            + w10 * arr[..., i1[:, None], j0[None, :]]
            + w01 * arr[..., i0[:, None], j1[None, :]]
            + w11 * arr[..., i1[:, None], j1[None, :]])


def _oblique_intensities_dev(xp, chi, S, tau_top, z: np.ndarray, dx: float, dy: float,
                             mus: np.ndarray, phi: float = 0.35) -> np.ndarray:
    """Bolometric emergent intensities (n_mu, nx, ny) along inclined rays (mus, phi).

    Uses the fused CUDA kernel (``gpu_rt.oblique_intensities``) on GPU, the multi-core Numba kernel
    (``cpu_numba.oblique_intensities``) on CPU when available, and falls back to the NumPy layer-by-layer loop."""
    from .gpu_ops import is_cupy

    mus_a = np.asarray(mus, dtype=np.float64)
    if len(mus_a) == 0:
        return np.empty((0, int(chi.shape[2]), int(chi.shape[3])), dtype=np.float64)

    if len(z) >= 2:
        if is_cupy(xp):
            from .gpu_rt import oblique_intensities as gpu_oblique
            return gpu_oblique(chi, S, tau_top, z, dx, dy, mus_a, phi=phi)
        from .cpu_numba import available as numba_ok, oblique_intensities as cpu_oblique
        if numba_ok():
            return cpu_oblique(chi, S, tau_top, z, dx, dy, mus_a, phi=phi)

    return np.stack([_oblique_intensity_numpy(xp, chi, S, tau_top, z, dx, dy, float(m), phi=phi)
                     for m in mus_a], axis=0)


def _oblique_intensity_numpy(xp, chi, S, tau_top, z: np.ndarray, dx: float, dy: float,
                             mu: float, phi: float = 0.35) -> np.ndarray:
    """Fallback bolometric emergent intensity along one inclined ray (mu, phi), streamed layer-by-layer on xp."""
    from .backend import to_numpy
    from .rt import _log_mean

    nz = len(z)
    tan_t = math.sqrt(max(1.0 - mu * mu, 0.0)) / mu
    dx_s = (z - float(z[0])) * tan_t * math.cos(phi) / dx
    dy_s = (z - float(z[0])) * tan_t * math.sin(phi) / dy
    dz_step = np.diff(z) / mu

    c0 = _shift_plane_dev(xp, chi[:, 0], float(dx_s[0]), float(dy_s[0]))
    s0 = _shift_plane_dev(xp, S[:, 0], float(dx_s[0]), float(dy_s[0]))
    c1 = _shift_plane_dev(xp, chi[:, 1], float(dx_s[1]), float(dy_s[1]))
    s1 = _shift_plane_dev(xp, S[:, 1], float(dx_s[1]), float(dy_s[1]))
    dt0 = _log_mean(xp, c0, c1) * float(dz_step[0])
    q = xp.maximum(-(s1 - s0) / xp.maximum(dt0, 1.0), -s0)

    c_prev, s_prev = c0, s0
    for k in range(1, nz):
        if k == 1:
            c_cur, s_cur = c1, s1
            dt = dt0
        else:
            c_cur = _shift_plane_dev(xp, chi[:, k], float(dx_s[k]), float(dy_s[k]))
            s_cur = _shift_plane_dev(xp, S[:, k], float(dx_s[k]), float(dy_s[k]))
            dt = _log_mean(xp, c_prev, c_cur) * float(dz_step[k - 1])
        ex = xp.exp(-dt)
        phi_e = xp.where(dt > 1e-6, -xp.expm1(-dt) / xp.maximum(dt, 1e-300), 1.0 - 0.5 * dt)
        q = q * ex - (s_cur - s_prev) * phi_e
        c_prev, s_prev = c_cur, s_cur

    tt_s = _shift_plane_dev(xp, tau_top, float(dx_s[-1]), float(dy_s[-1])) / mu
    I_b = s_prev + q * xp.exp(-tt_s)
    return np.asarray(to_numpy(xp.sum(xp.maximum(I_b, 0.0), axis=0)), dtype=np.float64)


def _oblique_intensity_dev(xp, chi, S, tau_top, z: np.ndarray, dx: float, dy: float,
                           mu: float, phi: float = 0.35) -> np.ndarray:
    """Bolometric emergent intensity along inclined ray (mu, phi) using fused GPU/Numba kernels when available."""
    return _oblique_intensities_dev(xp, chi, S, tau_top, z, dx, dy, np.array([float(mu)], dtype=np.float64),
                                    phi=phi)[0]


def extract_extra_frame_data(
    xp,
    sampler,
    prims,
    chi,
    S,
    I_top: np.ndarray,
    lt_grid: np.ndarray,
    T_bins: np.ndarray,
    ref_lt: np.ndarray,
    ref_T: np.ndarray,
    *,
    enabled: Optional[set] = None,
    Q_rad=None,
    eos_tab=None,
    tau_top=None,
    z: Optional[np.ndarray] = None,
    dx: float = 0.0,
    dy: float = 0.0,
    ref_clv: Optional[np.ndarray] = None,
    k_surf: int = 0,
    need_tau_xz: bool = True,
) -> Dict[str, object]:
    """Extract compact host-NumPy payloads for enabled extra movies + tau_xz in one pass over log_tau_3d.

    Only computes fields required by plots present in ``enabled``; transfers only compact 2D slices and 1D/2D
    histograms to the host / FrameWriter workers.
    """
    from .backend import to_numpy

    en = set(enabled) if enabled is not None else {"tomography", "cutaway3d", "T_tau_phase"}
    rho, vx, vy, vz, e, P, T = prims[:7]
    g1 = prims[7] if len(prims) > 7 else None
    nz, nx, ny = T.shape

    need_lt = bool(need_tau_xz or (en & {"tomography", "cutaway3d", "T_tau_phase",
                                         "shocks_vorticity", "power_spectrum", "radiative_engine"}))
    lt3d = sampler.log_tau_3d(rho, T, P, chi, S) if need_lt else None
    tau_xz = 10.0 ** np.asarray(to_numpy(lt3d[:, :, 0]), dtype=np.float64) if lt3d is not None else None
    out: Dict[str, object] = {"tau_xz": tau_xz}

    z_tau1_mm = None
    T_tau1 = None
    vz_tau1 = None

    # 1. Optical-depth tomography slices (4 levels)
    if "tomography" in en and lt3d is not None:
        tomo_slices = []
        for L, desc in TOMO_LEVELS:
            T_s = np.asarray(to_numpy(_slice_on_tau_dev(xp, lt3d, T, L)), dtype=np.float64)
            vz_s = np.asarray(to_numpy(_slice_on_tau_dev(xp, lt3d, vz, L)), dtype=np.float64) / 1e5
            z_s = np.asarray(to_numpy(_z_on_tau_dev(xp, lt3d, sampler.z_d, L)), dtype=np.float64) / MM
            tomo_slices.append({"L": L, "desc": desc, "T": T_s, "vz": vz_s, "z_mm": z_s})
            if L == 0.0:
                z_tau1_mm = z_s
                T_tau1 = T_s
                vz_tau1 = vz_s
        out["tomo"] = tomo_slices

    if lt3d is not None and z_tau1_mm is None and (en & {"cutaway3d", "shocks_vorticity", "radiative_engine"}):
        z_tau1_mm = np.asarray(to_numpy(_z_on_tau_dev(xp, lt3d, sampler.z_d, 0.0)), dtype=np.float64) / MM

    # 2. 3D cutaway box faces + tau=1 relief
    if "cutaway3d" in en and lt3d is not None:
        if T_tau1 is None:
            T_tau1 = np.asarray(to_numpy(_slice_on_tau_dev(xp, lt3d, T, 0.0)), dtype=np.float64)
        out["cube"] = {
            "I_top": np.array(I_top, dtype=np.float64),
            "T_y0": np.asarray(to_numpy(T[:, :, 0]), dtype=np.float64),
            "T_xm": np.asarray(to_numpy(T[:, -1, :]), dtype=np.float64),
            "z_tau1_mm": z_tau1_mm,
            "T_tau1": T_tau1,
        }

    # 3. 2D T - log10(tau_Ross) phase-space histogram (stride columns on large grids to keep <= ~64x64 samples)
    if "T_tau_phase" in en and lt3d is not None:
        sx = max(1, nx // 64)
        sy = max(1, ny // 64)
        lt_sub = np.asarray(to_numpy(lt3d[:, ::sx, ::sy]), dtype=np.float64).reshape(nz, -1)
        T_sub = np.asarray(to_numpy(T[:, ::sx, ::sy]), dtype=np.float64).reshape(nz, -1)
        vz_sub = np.asarray(to_numpy(vz[:, ::sx, ::sy]), dtype=np.float64).reshape(nz, -1) / 1e5
        n_col = lt_sub.shape[1]
        cols = np.arange(n_col)

        n_lt = len(lt_grid)
        H2d = np.zeros((len(T_bins) - 1, n_lt), dtype=np.float64)
        T_mean = np.full(n_lt, np.nan)
        T_std = np.full(n_lt, np.nan)
        T_up = np.full(n_lt, np.nan)
        T_dn = np.full(n_lt, np.nan)
        min_n = max(10, int(0.01 * n_col))

        for i, L in enumerate(lt_grid):
            cnt = np.sum(lt_sub > L, axis=0)
            ok = (cnt >= 1) & (cnt <= nz - 1)
            if np.count_nonzero(ok) < min_n:
                continue
            k = np.clip(cnt[ok] - 1, 0, nz - 2)
            c_ok = cols[ok]
            l0 = lt_sub[k, c_ok]
            l1 = lt_sub[k + 1, c_ok]
            w = np.clip((l0 - L) / np.where(l0 - l1 != 0.0, l0 - l1, 1.0), 0.0, 1.0)
            Ti = T_sub[k, c_ok] + w * (T_sub[k + 1, c_ok] - T_sub[k, c_ok])
            vzi = vz_sub[k, c_ok] + w * (vz_sub[k + 1, c_ok] - vz_sub[k, c_ok])
            H2d[:, i], _ = np.histogram(Ti, bins=T_bins)
            T_mean[i] = float(np.mean(Ti))
            T_std[i] = float(np.std(Ti))
            up = vzi > 0.0
            dn = vzi < 0.0
            if np.count_nonzero(up) >= min_n:
                T_up[i] = float(np.mean(Ti[up]))
            if np.count_nonzero(dn) >= min_n:
                T_dn[i] = float(np.mean(Ti[dn]))

        col_max = np.max(H2d, axis=0, keepdims=True)
        H_norm = np.where(col_max > 0.0, H2d / np.maximum(col_max, 1e-30), 0.0)
        out["phase"] = {
            "lt_grid": lt_grid,
            "T_bins": T_bins,
            "H_norm": H_norm.astype(np.float32),
            "T_mean": T_mean,
            "T_std": T_std,
            "T_up": T_up,
            "T_dn": T_dn,
            "ref_lt": ref_lt,
            "ref_T": ref_T,
        }

    # 4. Center-to-limb darkening & oblique granulation views
    if "limb_darkening" in en and tau_top is not None and z is not None and dx > 0.0 and dy > 0.0:
        mus_c = np.asarray(CLV_MUS_CURVE, dtype=np.float64)
        img_set = set(CLV_MUS_IMG)
        oblique_idx = [idx for idx, m in enumerate(mus_c) if abs(m - 1.0) >= 1e-9]
        oblique_imgs = _oblique_intensities_dev(
            xp, chi, S, tau_top, z, dx, dy, mus_c[oblique_idx], phi=0.35) if oblique_idx else None
        oblique_map = {idx: oblique_imgs[k] for k, idx in enumerate(oblique_idx)}
        I_means = np.empty(len(mus_c), dtype=np.float64)
        I_stds = np.empty(len(mus_c), dtype=np.float64)
        contrasts = np.empty(len(mus_c), dtype=np.float64)
        imgs = {}
        for idx, m in enumerate(mus_c):
            Im = np.array(I_top, dtype=np.float64) if idx not in oblique_map else oblique_map[idx]
            im_m = float(np.mean(Im))
            im_s = float(np.std(Im))
            I_means[idx] = im_m
            I_stds[idx] = im_s
            contrasts[idx] = 100.0 * im_s / max(im_m, 1e-300)
            if float(m) in img_set:
                imgs[float(m)] = Im
        out["limb_darkening"] = {
            "mus_img": list(CLV_MUS_IMG),
            "imgs": [imgs[float(m)] for m in CLV_MUS_IMG],
            "mus_curve": mus_c,
            "I_means": I_means,
            "I_stds": I_stds,
            "contrasts": contrasts,
            "I1d_curve": None if ref_clv is None else np.asarray(ref_clv, dtype=np.float64),
        }

    # 5. Shocks, Mach number, intergranular vorticity & turbulent pressure
    if "shocks_vorticity" in en and lt3d is not None and z is not None and dx > 0.0 and dy > 0.0:
        v2 = vx * vx + vy * vy + vz * vz
        g1_v = g1 if g1 is not None else 5.0 / 3.0
        cs = xp.sqrt(xp.maximum(g1_v * P / xp.maximum(rho, 1e-300), 1.0))
        mach = xp.sqrt(v2) / cs
        m_xz = np.asarray(to_numpy(mach[:, :, 0]), dtype=np.float64)
        m_mean = np.asarray(to_numpy(xp.mean(mach, axis=(1, 2))), dtype=np.float64)
        m_max = np.asarray(to_numpy(xp.max(mach, axis=(1, 2))), dtype=np.float64)
        # 95th percentile per height layer (compact on host or device)
        m_p95 = np.asarray(to_numpy(xp.percentile(mach, 95.0, axis=(1, 2))), dtype=np.float64)

        # Compression -div(v) on the y = 0 slice only (uses y = -1, 0, +1 planes: tiny!)
        vx0 = np.asarray(to_numpy(vx[:, :, 0]), dtype=np.float64)
        vz0 = np.asarray(to_numpy(vz[:, :, 0]), dtype=np.float64)
        vy_p = np.asarray(to_numpy(vy[:, :, 1 % ny]), dtype=np.float64)
        vy_m = np.asarray(to_numpy(vy[:, :, ny - 1]), dtype=np.float64)
        dvx_dx = (np.roll(vx0, -1, axis=1) - np.roll(vx0, 1, axis=1)) / (2.0 * dx)
        dvy_dy = (vy_p - vy_m) / (2.0 * dy)
        dvz_dz = np.gradient(vz0, z, axis=0)
        comp_xz = -(dvx_dx + dvy_dy + dvz_dz)

        # Vertical vorticity omega_z = dvy/dx - dvx/dy sliced onto tau_Ross = 1
        dvy_dx = (xp.roll(vy, -1, axis=1) - xp.roll(vy, 1, axis=1)) / (2.0 * dx)
        dvx_dy = (xp.roll(vx, -1, axis=2) - xp.roll(vx, 1, axis=2)) / (2.0 * dy)
        om_tau1 = np.asarray(to_numpy(_slice_on_tau_dev(xp, lt3d, dvy_dx - dvx_dy, 0.0)), dtype=np.float64)

        P_m = xp.maximum(xp.mean(P, axis=(1, 2)), 1e-300)
        pt_pg = np.asarray(to_numpy(xp.mean(rho * vz * vz, axis=(1, 2)) / P_m), dtype=np.float64)
        pt_iso = np.asarray(to_numpy(xp.mean(rho * v2 / 3.0, axis=(1, 2)) / P_m), dtype=np.float64)
        out["shocks_vorticity"] = {
            "m_xz": m_xz,
            "comp_xz": comp_xz,
            "om_tau1": om_tau1,
            "z_tau1_xz": z_tau1_mm[:, 0],
            "m_mean": m_mean,
            "m_p95": m_p95,
            "m_max": m_max,
            "pt_pg": pt_pg,
            "pt_iso": pt_iso,
        }

    # 6. Granulation power spectra, scale vs. depth & upflow/downflow statistics
    if "power_spectrum" in en and lt3d is not None and dx > 0.0 and dy > 0.0:
        kx = 2.0 * math.pi * np.fft.fftfreq(nx, d=dx / MM)
        ky = 2.0 * math.pi * np.fft.fftfreq(ny, d=dy / MM)
        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        K = np.sqrt(KX * KX + KY * KY)
        dk = float(kx[1] - kx[0]) if nx > 1 else 1.0
        k_bins = np.arange(0.5 * dk, float(np.max(kx)) + 0.5 * dk, dk)
        k_cen = 0.5 * (k_bins[:-1] + k_bins[1:])
        n_kb = len(k_cen)
        # Integer bin index per (kx, ky) mode for fast vectorized bincount on host
        k_idx = np.floor((K - 0.5 * dk) / dk).astype(np.int64)
        valid_k = (k_idx >= 0) & (k_idx < n_kb)
        k_flat = k_idx[valid_k]
        norm2 = float(nx * ny) ** 2

        # Intensity power spectrum on host (small 2D array)
        I_rel = I_top / max(float(np.mean(I_top)), 1e-300)
        pI2 = np.abs(np.fft.fft2(I_rel - np.mean(I_rel))) ** 2 / norm2
        P_I = np.bincount(k_flat, weights=pI2[valid_k], minlength=n_kb) / dk

        # Batched 2D kinetic-energy spectrum across all z layers on xp (GPU or CPU)
        p_ke = (xp.abs(xp.fft.fft2(vx - xp.mean(vx, axis=(1, 2), keepdims=True), axes=(1, 2))) ** 2
                + xp.abs(xp.fft.fft2(vy - xp.mean(vy, axis=(1, 2), keepdims=True), axes=(1, 2))) ** 2
                + xp.abs(xp.fft.fft2(vz - xp.mean(vz, axis=(1, 2), keepdims=True), axes=(1, 2))) ** 2)
        p_ke = np.asarray(to_numpy(p_ke), dtype=np.float64) * (0.5 / (1e10 * norm2))   # (km/s)^2
        E_kz = np.zeros((nz, n_kb), dtype=np.float64)
        P_v_surf = np.zeros(n_kb, dtype=np.float64)
        for kz in range(nz):
            pk = np.bincount(k_flat, weights=p_ke[kz][valid_k], minlength=n_kb) / dk
            if kz == k_surf:
                P_v_surf = pk
            ek_w = k_cen * pk
            E_kz[kz] = ek_w / max(float(np.max(ek_w)), 1e-30)

        f_up = 100.0 * np.asarray(to_numpy(xp.mean(vz > 0.0, axis=(1, 2))), dtype=np.float64)
        if vz_tau1 is None:
            vz_tau1 = np.asarray(to_numpy(_slice_on_tau_dev(xp, lt3d, vz, 0.0)), dtype=np.float64) / 1e5
        out["power_spectrum"] = {
            "k_cen": k_cen,
            "P_I": P_I,
            "P_v": P_v_surf,
            "E_kz": E_kz.astype(np.float32),
            "f_up": f_up,
            "vz_tau1": vz_tau1,
        }

    # 7. Radiative cooling/heating engine, specific entropy & electron-density ionization front
    if "radiative_engine" in en and lt3d is not None and Q_rad is not None and eos_tab is not None:
        q_spec = Q_rad / xp.maximum(rho, 1e-300)
        q_xz = np.asarray(to_numpy(q_spec[:, :, 0]), dtype=np.float64)
        q_tau1 = np.asarray(to_numpy(_slice_on_tau_dev(xp, lt3d, q_spec, 0.0)), dtype=np.float64)
        # Entropy & n_e evaluated only on the 2D y = 0 slice (microseconds, zero 3D overhead)
        rho_xz = np.asarray(to_numpy(rho[:, :, 0]), dtype=np.float64)
        e_xz = np.asarray(to_numpy(e[:, :, 0]), dtype=np.float64)
        s_xz = np.full_like(rho_xz, np.nan)
        if eos_tab.s is not None:
            lr, le = eos_tab.lrho, eos_tab.le
            ix = np.clip((np.log10(np.maximum(rho_xz, 1e-300)) - lr[0]) / (lr[1] - lr[0]), 0.0, len(lr) - 1.000001)
            iy = np.clip((np.log10(np.maximum(e_xz + eos_tab.e_off, 1.0)) - le[0]) / (le[1] - le[0]),
                         0.0, len(le) - 1.000001)
            i0, j0 = ix.astype(np.int64), iy.astype(np.int64)
            fx, fy = ix - i0, iy - j0
            st = np.asarray(eos_tab.s, dtype=np.float64)
            s_xz = ((1.0 - fx) * ((1.0 - fy) * st[i0, j0] + fy * st[i0, j0 + 1])
                    + fx * ((1.0 - fy) * st[i0 + 1, j0] + fy * st[i0 + 1, j0 + 1]))
        ne_xz = eos_tab.electron_density(rho_xz, e_xz)
        out["radiative_engine"] = {
            "q_xz": q_xz,
            "q_tau1": q_tau1,
            "s_xz": s_xz,
            "ne_xz": ne_xz,
            "z_tau1_xz": z_tau1_mm[:, 0],
        }

    return out


# ====================================================================== renderers
def render_tomography_frame(
    path: str,
    t: float,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    tomo_slices: Sequence[dict],
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 1: Horizontal T (top) and v_z (bottom) slices on 4 constant log10 tau_Ross surfaces."""
    th = _DARK_THEME
    with plt.rc_context(_rc_theme(dark=True, font_size=12)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])
        ext_xy = [float(x_mm[0]), float(x_mm[-1]), float(y_mm[0]), float(y_mm[-1])]
        n_col = len(tomo_slices)
        left, right, bottom, top = 0.72, 14.82, 0.62, 7.12
        hgap, vgap = 0.86, 0.62
        w = (right - left - (n_col - 1) * hgap) / max(n_col, 1)
        h = (top - bottom - vgap) / 2.0

        for col, sl in enumerate(tomo_slices):
            L = float(sl["L"])
            desc = sl["desc"]
            T_s = np.asarray(sl["T"], dtype=np.float64)
            vz_s = np.asarray(sl["vz"], dtype=np.float64)
            z_mean_km = float(np.nanmean(sl["z_mm"]) * 1000.0)
            t_mean = float(np.nanmean(T_s))
            t_rms = float(np.nanstd(T_s))
            x0 = left + col * (w + hgap)

            # Top row: Temperature
            ax = fig.add_axes([x0 / 16.0, (bottom + h + vgap) / 9.0, w / 16.0, h / 9.0])
            vmin_t, vmax_t = np.nanpercentile(T_s, [1.5, 98.5])
            if not (math.isfinite(vmin_t) and math.isfinite(vmax_t)) or vmax_t <= vmin_t + 1.0:
                c0 = t_mean if math.isfinite(t_mean) else 5000.0
                vmin_t, vmax_t = c0 - 50.0, c0 + 50.0
            im = ax.imshow(T_s.T, origin="lower", extent=ext_xy, cmap="magma",
                           interpolation="bicubic", vmin=vmin_t, vmax=vmax_t)
            ax.set_title(rf"$\log_{{10}}\,\tau_\mathrm{{Ross}} = {L:+.0f}$  ($\langle z\rangle = {z_mean_km:+.0f}$ km)"
                         + f"\n{desc}", fontsize=12, pad=5)
            if col == 0:
                ax.set_ylabel("$y$ [Mm]")
            else:
                ax.tick_params(axis="y", labelleft=False)
            ax.text(0.03, 0.96, rf"$\langle T\rangle={t_mean:.0f}\pm{t_rms:.0f}$ K",
                    transform=ax.transAxes, ha="left", va="top", fontsize=10, color="white",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#000000", ec="none", alpha=0.62))
            bx0, by0, bw, bh = ax.get_position().bounds
            cax = fig.add_axes([bx0 + bw + 0.08 / 16.0, by0, 0.16 / 16.0, bh])
            cb = fig.colorbar(im, cax=cax)
            cb.outline.set_edgecolor(th["spine_c"]); cb.outline.set_linewidth(0.7)
            cb.ax.tick_params(labelsize=8.8)
            if col == n_col - 1:
                cb.set_label("$T$ [K]", color=th["fg"])

            # Bottom row: Vertical velocity v_z
            ax = fig.add_axes([x0 / 16.0, bottom / 9.0, w / 16.0, h / 9.0])
            vlim = _sym_limit(vz_s, 99, 0.3)
            im2 = ax.imshow(vz_s.T, origin="lower", extent=ext_xy, cmap="RdBu_r",
                            interpolation="bicubic", vmin=-vlim, vmax=vlim)
            if np.any(np.isfinite(vz_s)) and float(np.nanmin(vz_s)) < 0.0 < float(np.nanmax(vz_s)):
                ax.contour(x_mm, y_mm, vz_s.T, levels=[0.0], colors=["#000000"], linewidths=0.35, alpha=0.25)
            ax.set_xlabel("$x$ [Mm]")
            if col == 0:
                ax.set_ylabel("$y$ [Mm]")
            else:
                ax.tick_params(axis="y", labelleft=False)
            ax.set_title(rf"$v_z$ at $\log_{{10}}\,\tau = {L:+.0f}$  ($v_{{z,\mathrm{{rms}}}} = {float(np.sqrt(np.nanmean(vz_s * vz_s))):.2f}$ km s$^{{-1}}$)",
                         fontsize=12, pad=4)
            bx0, by0, bw, bh = ax.get_position().bounds
            cax2 = fig.add_axes([bx0 + bw + 0.08 / 16.0, by0, 0.16 / 16.0, bh])
            cb2 = fig.colorbar(im2, cax=cax2)
            cb2.outline.set_edgecolor(th["spine_c"]); cb2.outline.set_linewidth(0.7)
            cb2.ax.tick_params(labelsize=8.8)
            if col == n_col - 1:
                cb2.set_label(r"$v_z$ [km s$^{-1}$]", color=th["fg"])

        _title(fig, f"{title}   optical-depth tomography", t, t_unit_s, t_unit, teff_now, teff_in, subtitle, dark=True)
        fig.savefig(path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_cutaway_frame(
    path: str,
    t: float,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    z_mm: np.ndarray,
    cube: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 2: 3D cutaway box (I top, log T sides, tau_Ross = 1 cyan cut) + 3D tau_Ross = 1 surface relief."""
    th = _DARK_THEME
    with plt.rc_context(_rc_theme(dark=True, font_size=12)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])

        I_top = np.asarray(cube["I_top"], dtype=np.float64)
        I_rel = I_top / max(float(np.mean(I_top)), 1e-300)
        T_y0 = np.maximum(np.asarray(cube["T_y0"], dtype=np.float64), 1.0)
        T_xm = np.maximum(np.asarray(cube["T_xm"], dtype=np.float64), 1.0)
        z_tau1_mm = np.asarray(cube["z_tau1_mm"], dtype=np.float64)
        T_tau1 = np.maximum(np.asarray(cube["T_tau1"], dtype=np.float64), 1.0)
        # columns that do not reach tau = 1 (NaN): drawn at the mean (the surface is resampled below)
        for arr in (z_tau1_mm, T_tau1):
            bad = ~np.isfinite(arr)
            if bad.any():
                arr[bad] = float(np.nanmean(arr)) if (~bad).any() else 0.0

        # True (unsmoothed) peak-to-valley relief for the title
        ptp_km = float(np.nanmax(z_tau1_mm * 1000.0) - np.nanmin(z_tau1_mm * 1000.0)) if np.any(np.isfinite(z_tau1_mm)) else 0.0

        # Visual-only smoothing + bicubic upsampling onto a 128 x 128 mesh for smooth 3D rendering (160 until
        # 2026-12-21: the drawing time grows with the number of quads, 1.6x more at 160)
        from scipy.ndimage import gaussian_filter

        n_surf = 192
        I_s = _resize_smooth(I_rel, n_surf, sigma=0.7, periodic_0=True, periodic_1=True)
        T_y0_s = np.exp(_resize_smooth(np.log(T_y0), n_surf, sigma=0.6, periodic_0=False, periodic_1=True))
        T_xm_s = np.exp(_resize_smooth(np.log(T_xm), n_surf, sigma=0.6, periodic_0=False, periodic_1=True))
        z_tau1_sm = gaussian_filter(z_tau1_mm, sigma=1.1, mode="wrap")
        z_rel_km = _resize_smooth(z_tau1_sm * 1000.0, n_surf, sigma=0.0)
        T_t1_s = _resize_smooth(T_tau1, n_surf, sigma=0.85, periodic_0=True, periodic_1=True)

        xm0, xm1 = float(x_mm[0]), float(x_mm[-1])
        ym0, ym1 = float(y_mm[0]), float(y_mm[-1])
        zm0, zm1 = float(z_mm[0]), float(z_mm[-1])
        xu = np.linspace(xm0, xm1, n_surf)
        yu = np.linspace(ym0, ym1, n_surf)
        zu = np.interp(np.linspace(0.0, len(z_mm) - 1.0, n_surf), np.arange(len(z_mm)), z_mm)

        iv0, iv1 = np.percentile(I_rel, [1.0, 99.2])
        if iv1 <= iv0 + 1e-12:
            iv0, iv1 = iv0 - 0.1, iv1 + 0.1
        norm_I = plt.Normalize(vmin=iv0, vmax=iv1)

        T_comb = np.concatenate([T_y0.ravel(), T_xm.ravel()])
        T_lo = max(float(np.percentile(T_comb, 0.5)), 200.0)
        T_hi = max(float(np.percentile(T_comb, 99.8)), T_lo * 1.2)
        norm_T = LogNorm(vmin=T_lo, vmax=T_hi)

        # --- Left: 3D Cutaway Box ---
        ax1 = fig.add_axes([0.005, 0.04, 0.48, 0.78], projection="3d", facecolor=th["bg"])
        ax1.set_facecolor(th["bg"])

        Xt, Yt = np.meshgrid(xu, yu, indexing="ij")
        _fast_planar_surface(ax1, 0, xu, 1, yu, 2, zm1, plt.cm.afmhot(norm_I(np.clip(I_s, iv0, iv1))))
        _fast_planar_surface(ax1, 2, zu, 0, xu, 1, ym0, plt.cm.magma(norm_T(np.clip(T_y0_s, T_lo, T_hi))))
        _fast_planar_surface(ax1, 2, zu, 1, yu, 0, xm1, plt.cm.magma(norm_T(np.clip(T_xm_s, T_lo, T_hi))))

        ax1.plot(x_mm, np.full_like(x_mm, ym0 - 0.003 * (ym1 - ym0)), z_tau1_sm[:, 0],
                 color=th["tau_c"], lw=2.0, zorder=20)
        ax1.plot(np.full_like(y_mm, xm1 + 0.003 * (xm1 - xm0)), y_mm, z_tau1_sm[-1, :],
                 color=th["tau_c"], lw=2.0, zorder=20)

        edge_kw = dict(color="#FFFFFF", lw=0.7, alpha=0.45, zorder=25)
        ax1.plot([xm0, xm1], [ym0, ym0], [zm1, zm1], **edge_kw)
        ax1.plot([xm1, xm1], [ym0, ym1], [zm1, zm1], **edge_kw)
        ax1.plot([xm1, xm1], [ym0, ym0], [zm0, zm1], **edge_kw)

        ax1.set_box_aspect((max(xm1 - xm0, 1e-6), max(ym1 - ym0, 1e-6), max(zm1 - zm0, 1e-6) * 1.15))
        ax1.view_init(elev=25, azim=-52)
        ax1.set_xlim(xm0, xm1); ax1.set_ylim(ym0, ym1); ax1.set_zlim(zm0, zm1)
        ax1.set_xlabel("$x$ [Mm]", labelpad=6)
        ax1.set_ylabel("$y$ [Mm]", labelpad=6)
        ax1.set_zlabel("$z$ [Mm]", labelpad=6)
        for pane in (ax1.xaxis.pane, ax1.yaxis.pane, ax1.zaxis.pane):
            pane.fill = False
            pane.set_edgecolor(th["grid_c"])
        for axis in ("x", "y", "z"):
            ax1.tick_params(axis=axis, colors=th["sub_fg"], labelsize=10.5)
        ax1.set_title(r"3D Cutaway Box: $I(\mu=1)$ top, $\log T$ sides, $\tau_\mathrm{Ross}=1$ (cyan)",
                      fontsize=12.0, fontweight="bold", color=th["fg"], pad=4)

        sm_T = plt.cm.ScalarMappable(cmap="magma", norm=norm_T)
        cax1 = fig.add_axes([0.502, 0.16, 0.013, 0.54])
        cb1 = fig.colorbar(sm_T, cax=cax1)
        tks, lbls = _log_T_ticks(T_lo, T_hi)
        cb1.set_ticks(tks); cb1.set_ticklabels(lbls); cb1.minorticks_off()
        cb1.outline.set_edgecolor(th["spine_c"]); cb1.set_label("$T$ [K] (sides)", color=th["fg"])

        # --- Right: 3D Corrugated tau_Ross = 1 Surface Relief ---
        ax2 = fig.add_axes([0.555, 0.145, 0.39, 0.67], projection="3d", facecolor=th["bg"])
        ax2.set_facecolor(th["bg"])
        tv0, tv1 = np.nanpercentile(T_tau1, [1.5, 98.5])
        if not (math.isfinite(tv0) and math.isfinite(tv1)) or tv1 <= tv0 + 1.0:
            cm = float(np.nanmean(T_tau1)) if np.any(np.isfinite(T_tau1)) else 5000.0
            tv0, tv1 = cm - 50.0, cm + 50.0
        norm_Ts = plt.Normalize(vmin=tv0, vmax=tv1)
        _fast_surface(ax2, Xt, Yt, z_rel_km, plt.cm.afmhot(norm_Ts(np.clip(_face_avg(T_t1_s), tv0, tv1))),
                      shade=True)
        ax2.view_init(elev=35, azim=-52)
        ax2.set_box_aspect((1.0, 1.0, 0.38))
        if ptp_km < 1.0:
            zmid = float(np.nanmean(z_rel_km)) if np.any(np.isfinite(z_rel_km)) else 0.0
            ax2.set_zlim(zmid - 50.0, zmid + 50.0)
        ax2.set_xlabel("$x$ [Mm]", labelpad=6)
        ax2.set_ylabel("$y$ [Mm]", labelpad=6)
        ax2.set_zlabel(r"$z(\tau=1)$ [km]", labelpad=7)
        for pane in (ax2.xaxis.pane, ax2.yaxis.pane, ax2.zaxis.pane):
            pane.fill = False
            pane.set_edgecolor(th["grid_c"])
        for axis in ("x", "y", "z"):
            ax2.tick_params(axis=axis, colors=th["sub_fg"], labelsize=10.2)
        ax2.set_title(r"Corrugated $\tau_\mathrm{Ross} = 1$ Surface Relief"
                      + f"\n(peak-to-valley {ptp_km:.0f} km, colored by $T$)",
                      fontsize=12, fontweight="bold", color=th["fg"], pad=4)

        # Horizontal colorbar cleanly below ax2 (zero overlap with z-axis label)
        sm_Ts = plt.cm.ScalarMappable(cmap="afmhot", norm=norm_Ts)
        cax2 = fig.add_axes([0.615, 0.082, 0.28, 0.022])
        cb2 = fig.colorbar(sm_Ts, cax=cax2, orientation="horizontal")
        cb2.outline.set_edgecolor(th["spine_c"])
        cb2.ax.tick_params(labelsize=8.8)
        cb2.set_label(r"$T(\tau_\mathrm{Ross}=1)$ [K]", color=th["fg"], labelpad=3)

        _title(fig, f"{title}   3D cutaway & optical surface", t, t_unit_s, t_unit, teff_now, teff_in, subtitle, dark=True)
        fig.savefig(path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_hovmoller_frame(
    path: str,
    t: float,
    z_mm: np.ndarray,
    hov: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 3: Time-height (Hovmöller) evolution of convective flux, total flux balance, and <v_z>(t, z)."""
    th = _DARK_THEME
    tt = np.asarray(hov["t"], dtype=np.float64) / t_unit_s
    # normalised by a running mean of F_top (5% of the history, centred): the deep fluxes do not follow the
    # surface's instantaneous fluctuations (normalising by F_top(t) put them into F_conv / F_top deep down)
    F_top = np.maximum(np.asarray(hov["F_top"], dtype=np.float64), 1e-300)
    nw = max(1, int(0.05 * len(F_top)))
    if nw > 1:
        ker = np.ones(nw)
        F_top = np.convolve(F_top, ker, mode="same") / np.convolve(np.ones_like(F_top), ker, mode="same")
    z_tau1_mm = np.asarray(hov["z_tau1"], dtype=np.float64) / MM
    F_rad = np.asarray(hov["F_rad"], dtype=np.float64) / F_top[:, None]
    F_conv = np.asarray(hov["F_conv"], dtype=np.float64) / F_top[:, None]
    F_kin = np.asarray(hov["F_kin"], dtype=np.float64) / F_top[:, None]
    F_err = (F_rad + F_conv + F_kin) - 1.0
    vz_m = np.asarray(hov["vz_mean"], dtype=np.float64) / 1e5 if "vz_mean" in hov else None
    has_vz = vz_m is not None and np.any(np.isfinite(vz_m))

    with plt.rc_context(_rc_theme(dark=True, font_size=12)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])
        n_rows = 3 if has_vz else 2
        left, right, bottom, top, vgap = 1.15, 14.20, 0.65, 7.42, 0.56
        h = (top - bottom - (n_rows - 1) * vgap) / n_rows
        w = right - left
        axes = [fig.add_axes([left / 16.0, (top - (r + 1) * h - r * vgap) / 9.0, w / 16.0, h / 9.0])
                for r in range(n_rows)]

        # Panel 0: Convective enthalpy flux
        ax = axes[0]
        im1 = ax.pcolormesh(tt, z_mm, F_conv.T, cmap="inferno", vmin=-0.1, vmax=1.25,
                            shading="gouraud", rasterized=True)
        ax.plot(tt, z_tau1_mm, color=th["tau_c"], lw=1.4, label=r"mean $\tau_\mathrm{Ross}=1$ height")
        ax.axhline(0.0, color="white", ls="--", lw=0.6, alpha=0.45)
        ax.set_ylabel("height $z$ [Mm]")
        ax.set_title(rf"Convective enthalpy flux $F_\mathrm{{enth}}(t, z) / F_\mathrm{{top}}$  ({len(tt)} samples)",
                     fontsize=12, fontweight="bold", pad=4)
        ax.legend(fontsize=10, loc="upper right", framealpha=0.85)
        bx0, by0, bw, bh = ax.get_position().bounds
        c1 = fig.colorbar(im1, cax=fig.add_axes([bx0 + bw + 0.14 / 16.0, by0, 0.22 / 16.0, bh]))
        c1.outline.set_edgecolor(th["spine_c"]); c1.set_label(r"$F_\mathrm{enth} / F_\mathrm{top}$", color=th["fg"])

        # Panel 1: Flux imbalance
        ax = axes[1]
        im2 = ax.pcolormesh(tt, z_mm, F_err.T, cmap="RdBu_r",
                            norm=TwoSlopeNorm(vmin=-0.4, vcenter=0.0, vmax=0.4),
                            shading="gouraud", rasterized=True)
        ax.plot(tt, z_tau1_mm, color=th["tau_c"], lw=1.2, alpha=0.85)
        ax.axhline(0.0, color="white", ls="--", lw=0.6, alpha=0.45)
        ax.set_ylabel("height $z$ [Mm]")
        ax.set_title(r"Total flux imbalance $(F_\mathrm{rad}+F_\mathrm{enth}+F_\mathrm{kin})/F_\mathrm{top} - 1$  (waves & relaxation)",
                     fontsize=12, fontweight="bold", pad=4)
        bx0, by0, bw, bh = ax.get_position().bounds
        c2 = fig.colorbar(im2, cax=fig.add_axes([bx0 + bw + 0.14 / 16.0, by0, 0.22 / 16.0, bh]))
        c2.outline.set_edgecolor(th["spine_c"]); c2.set_label(r"$F_\mathrm{tot}/F_\mathrm{top} - 1$", color=th["fg"])

        # Panel 2: Mass-weighted horizontal mean vertical velocity <rho v_z> / <rho>
        if has_vz:
            ax = axes[2]
            vlim = _sym_limit(vz_m, 98, 0.15)
            im3 = ax.pcolormesh(tt, z_mm, vz_m.T, cmap="coolwarm",
                                vmin=-vlim, vmax=vlim, shading="gouraud", rasterized=True)
            ax.plot(tt, z_tau1_mm, color=th["tau_c"], lw=1.1, alpha=0.75)
            ax.axhline(0.0, color="white", ls="--", lw=0.6, alpha=0.45)
            ax.set_ylabel("height $z$ [Mm]")
            ax.set_title(r"Mean vertical velocity $\langle \rho v_z\rangle/\langle\rho\rangle(t, z)$  (radial $p$-mode oscillations)",
                         fontsize=12, fontweight="bold", pad=4)
            bx0, by0, bw, bh = ax.get_position().bounds
            c3 = fig.colorbar(im3, cax=fig.add_axes([bx0 + bw + 0.14 / 16.0, by0, 0.22 / 16.0, bh]))
            c3.outline.set_edgecolor(th["spine_c"]); c3.set_label(r"$\langle v_z\rangle$ [km s$^{-1}$]", color=th["fg"])

        x_lo = float(tt[0])
        x_hi = max(float(tt[-1]), x_lo + 1e-6)
        for idx_a, a in enumerate(axes):
            a.set_xlim(x_lo, x_hi)
            a.set_ylim(float(z_mm[0]), float(z_mm[-1]))
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
            if idx_a < n_rows - 1:
                plt.setp(a.get_xticklabels(), visible=False)
            else:
                a.set_xlabel(f"time [{t_unit}]")

        _title(fig, f"{title}   time–height wave & flux evolution", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        fig.savefig(path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_phase_frame(
    path: str,
    t: float,
    phase: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
    radial: bool = False,
) -> None:
    """Movie 4: 2D T - log10(tau_Ross) column-density heatmap with upflow/downflow (or outflow/inflow) split."""
    th = _DARK_THEME
    lt_grid = np.asarray(phase["lt_grid"], dtype=np.float64)
    T_bins = np.asarray(phase["T_bins"], dtype=np.float64)
    H_norm = np.asarray(phase["H_norm"], dtype=np.float64)
    T_mean = np.asarray(phase["T_mean"], dtype=np.float64)
    T_std = np.asarray(phase["T_std"], dtype=np.float64)
    T_up = np.asarray(phase["T_up"], dtype=np.float64)
    T_dn = np.asarray(phase["T_dn"], dtype=np.float64)
    ref_lt = np.asarray(phase["ref_lt"], dtype=np.float64)
    ref_T = np.asarray(phase["ref_T"], dtype=np.float64)

    with plt.rc_context(_rc_theme(dark=True, font_size=12)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])
        ax_top = fig.add_axes([1.22 / 16.0, 2.55 / 9.0, 12.95 / 16.0, 4.92 / 9.0])
        ax_bot = fig.add_axes([1.22 / 16.0, 0.65 / 9.0, 12.95 / 16.0, 1.62 / 9.0], sharex=ax_top)

        T_cen = 0.5 * (T_bins[:-1] + T_bins[1:])
        im = ax_top.pcolormesh(lt_grid, T_cen, H_norm, cmap="inferno",
                               norm=PowerNorm(gamma=0.45, vmin=0.005, vmax=1.0),
                               shading="gouraud", rasterized=True)
        ax_top.axvline(0.0, color=th["tau_c"], ls=":", lw=1.0, alpha=0.75)
        lbl_up = r"outflows ($v_r > 0$)" if radial else r"upflows ($v_z > 0$)"
        lbl_dn = r"inflows ($v_r < 0$)" if radial else r"downflows ($v_z < 0$)"
        if np.any(np.isfinite(T_up)):
            ax_top.plot(lt_grid, T_up, color=th["teff_c"], ls="--", lw=1.8, label=lbl_up)
        if np.any(np.isfinite(T_dn)):
            ax_top.plot(lt_grid, T_dn, color=th["vrms_c"], ls="--", lw=1.8, label=lbl_dn)
        if np.any(np.isfinite(T_mean)):
            ax_top.plot(lt_grid, T_mean, color="#FFFFFF", lw=2.1, label=r"$\langle\mathrm{3D}\rangle$ mean")
        ax_top.plot(ref_lt, ref_T, color="b", ls=":", lw=5.0, label="1D SPHERA reference")
        ax_top.set_ylim(float(T_bins[0]), float(T_bins[-1]))
        ax_top.set_ylabel("Temperature $T$ [K]")
        ax_top.set_title(r"Full 3D temperature distribution on $\tau_\mathrm{Ross}$ surfaces (normalized per $\log\tau$ slice)",
                         fontsize=12, fontweight="bold", pad=6)
        ax_top.legend(fontsize=10, loc="upper left", frameon=True, framealpha=0.88)
        ax_top.grid(color=th["grid_c"], lw=0.5, alpha=0.55)
        for sp in ("top", "right"):
            ax_top.spines[sp].set_visible(False)
        plt.setp(ax_top.get_xticklabels(), visible=False)

        cax = fig.add_axes([14.42 / 16.0, 2.55 / 9.0, 0.24 / 16.0, 4.92 / 9.0])
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_edgecolor(th["spine_c"])
        cb.set_label("relative ray density  (peak = 1)" if radial else "relative column density  (peak = 1)",
                     color=th["fg"])

        # Bottom strip: upflow/outflow - downflow/inflow contrast & horizontal/angular rms
        dT_ud = T_up - T_dn
        ax_bot.axvline(0.0, color=th["tau_c"], ls=":", lw=1.0, alpha=0.75)
        ax_bot.axhline(0.0, color=th["sub_fg"], ls="--", lw=0.8)
        lbl_diff = (r"$\langle T\rangle_\mathrm{out} - \langle T\rangle_\mathrm{in}$" if radial
                    else r"$\langle T\rangle_\mathrm{up} - \langle T\rangle_\mathrm{down}$")
        lbl_std = r"angular $\sigma_T$" if radial else r"horizontal $\sigma_T$"
        if np.any(np.isfinite(dT_ud)):
            ax_bot.fill_between(lt_grid, 0.0, dT_ud, where=dT_ud >= 0, color=th["teff_c"], alpha=0.25, interpolate=True)
            ax_bot.fill_between(lt_grid, 0.0, dT_ud, where=dT_ud < 0, color=th["vrms_c"], alpha=0.25, interpolate=True)
            ax_bot.plot(lt_grid, dT_ud, color=th["accent_c"], lw=1.9, label=lbl_diff)
        if np.any(np.isfinite(T_std)):
            ax_bot.plot(lt_grid, T_std, color=th["fg"], lw=1.5, ls="--", label=lbl_std)
        fin_d = dT_ud[np.isfinite(dT_ud)]
        fin_s = T_std[np.isfinite(T_std)]
        min_d = float(np.min(fin_d)) if fin_d.size else -100.0
        max_y = max(float(np.max(fin_d)) if fin_d.size else 200.0, float(np.max(fin_s)) if fin_s.size else 200.0)
        y_lo = min(min_d * 1.95, -200.0) if min_d < -20.0 else -100.0
        y_hi = max(max_y * 1.18, 250.0)
        ax_bot.set_ylim(y_lo, y_hi)
        #if not radial:
        #    neg_idx = np.where((lt_grid < -0.5) & np.isfinite(dT_ud) & (dT_ud < -25.0))[0]
        #    if neg_idx.size >= 5:
        #        mid_i = neg_idx[len(neg_idx) // 2]
        #        ax_bot.text(float(lt_grid[mid_i]), min_d * 1.15,
        #                    "reverse granulation (upflows cooler than downflows)",
        #                    color=th["vrms_c"], fontsize=10, ha="center", va="top", fontweight="bold")
        ax_bot.set_xlim(float(lt_grid[0]), float(lt_grid[-1]))
        ax_bot.set_xlabel(r"$\log_{10}\,\tau_\mathrm{Ross}$")
        ax_bot.set_ylabel(r"$\Delta T,\ \sigma_T$ [K]")
        ax_bot.grid(color=th["grid_c"], lw=0.5, alpha=0.65)
        for sp in ("top", "right"):
            ax_bot.spines[sp].set_visible(False)
        ax_bot.legend(fontsize=10.0, loc="upper left", frameon=True, framealpha=0.88)

        _title(fig, f"{title}   T–log τ phase-space density", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        fig.savefig(path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


# ====================================================================== global (star-in-a-box) support
class GlobalExtraExtractor:
    """Precomputed spherical ray-grid sampler for all four global (star-in-a-box) diagnostic movies.

    Samples calibrated Rosseland optical depth, temperature, and radial velocity along a (n_lat x n_lon)
    spherical grid of radial rays (vectorized trilinear interpolation on the backend xp) in one fast pass,
    returning compact host-NumPy payloads for FrameWriter worker processes.
    """

    def __init__(self, xp, opa_host, ref, N: int, dx: float, R1: float, GM: float, r_core: float,
                 n_lat: int = 36, n_lon: int = 72):
        from .export1d import _kappa_correction, _reference_profiles

        self.xp = xp
        self.N = int(N)
        self.dx = float(dx)
        self.R1 = float(R1)
        self.GM = float(GM)
        self.r_core = float(r_core)
        self.n_lat = int(n_lat)
        self.n_lon = int(n_lon)

        corr = _kappa_correction(opa_host, _reference_profiles(ref))
        self.corr = (xp.asarray(corr[0]), xp.asarray(corr[1]))
        self.lnB = xp.asarray(np.ascontiguousarray(opa_host.ln_B, dtype=np.float64))
        self.lT_B0 = float(opa_host.lT_B[0])
        self.lT_Bdxi = 1.0 / float(opa_host.lT_B[1] - opa_host.lT_B[0])
        self.nTB = len(opa_host.lT_B)

        self.lt_grid, self.T_bins, self.ref_lt, self.ref_T = phase_bounds_from_ref(ref, global_mode=True)

        # Cell-centered latitude/longitude grid and solid-angle weights
        dlat = math.pi / self.n_lat
        dlon = 2.0 * math.pi / self.n_lon
        self.lat = np.linspace(-0.5 * math.pi + 0.5 * dlat, 0.5 * math.pi - 0.5 * dlat, self.n_lat)
        self.lon = np.linspace(-math.pi + 0.5 * dlon, math.pi - 0.5 * dlon, self.n_lon)
        self.w_ang = np.cos(self.lat)[:, None] * np.ones((1, self.n_lon), dtype=np.float64)

        clat, slat = np.cos(self.lat)[:, None], np.sin(self.lat)[:, None]
        clon, slon = np.cos(self.lon)[None, :], np.sin(self.lon)[None, :]
        D = np.stack([clat * clon, clat * slon, np.broadcast_to(slat, (self.n_lat, self.n_lon))], axis=-1)

        # Radial samples every dx / 2 out to one cell inside the inscribed sphere (matches export1d.average_global)
        self.dr = 0.5 * self.dx
        r_max = max(0.5 * self.N * self.dx - self.dx, 2.0 * self.dr)
        self.rr = np.arange(0.5 * self.dr, r_max, self.dr, dtype=np.float64)
        if len(self.rr) < 4:
            self.rr = np.linspace(0.5 * self.dr, r_max, 4, dtype=np.float64)
            self.dr = float(self.rr[1] - self.rr[0])
        self.rr_R1 = self.rr / self.R1
        self.n_r = len(self.rr)
        self.g_top = self.GM / (float(self.rr[-1]) ** 2)

        # Precompute trilinear indices & weights on xp for full ray bundle and outer shell
        pos = D[:, :, None, :] * self.rr[None, None, :, None]    # (n_lat, n_lon, n_r, 3)
        self._ray_idx = self._prep_trilin(pos.reshape(-1, 3))
        pos_top = D * float(self.rr[-1])                         # (n_lat, n_lon, 3)
        self._top_idx = self._prep_trilin(pos_top.reshape(-1, 3))

        # Unit radial vectors on the interior N^3 grid for fast v_r calculation
        cc = (np.arange(self.N) + 0.5 - 0.5 * self.N) * self.dx
        self.c_r1 = cc / self.R1
        cc_d = xp.asarray(cc)
        X, Y, Z = cc_d[:, None, None], cc_d[None, :, None], cc_d[None, None, :]
        rm = xp.maximum(xp.sqrt(X * X + Y * Y + Z * Z), 1e-30)
        self._xh = X / rm
        self._yh = Y / rm
        self._zh = Z / rm

    def _prep_trilin(self, pos_flat: np.ndarray):
        xp = self.xp
        u = np.clip(pos_flat / self.dx + 0.5 * self.N - 0.5, 0.0, self.N - 1.000001)
        i = np.floor(u).astype(np.int64)
        f = u - i
        return (xp.asarray(i[:, 0]), xp.asarray(i[:, 1]), xp.asarray(i[:, 2]),
                xp.asarray(f[:, 0]), xp.asarray(f[:, 1]), xp.asarray(f[:, 2]))

    @staticmethod
    def _trilin(a, idx):
        ix, iy, iz, fx, fy, fz = idx
        omx, omy, omz = 1.0 - fx, 1.0 - fy, 1.0 - fz
        return (omx * omy * omz * a[ix, iy, iz]
                + omx * omy * fz * a[ix, iy, iz + 1]
                + omx * fy * omz * a[ix, iy + 1, iz]
                + omx * fy * fz * a[ix, iy + 1, iz + 1]
                + fx * omy * omz * a[ix + 1, iy, iz]
                + fx * omy * fz * a[ix + 1, iy, iz + 1]
                + fx * fy * omz * a[ix + 1, iy + 1, iz]
                + fx * fy * fz * a[ix + 1, iy + 1, iz + 1])

    def _calibrated_kappa(self, rho, T, P, chi, S):
        xp = self.xp
        nb = chi.shape[0]
        xB = xp.clip((xp.log10(xp.maximum(T, 1.0) * 1.001) - self.lT_B0) * self.lT_Bdxi, 0.0, self.nTB - 1.000001)
        iB = xB.astype(xp.int64)
        fB = xB - iB
        num = xp.zeros_like(T)
        den = xp.zeros_like(T)
        for b in range(nb):
            lnb = self.lnB[b]
            dB = xp.maximum(xp.exp((1.0 - fB) * lnb[iB] + fB * lnb[iB + 1]) - S[b], 0.0)
            num += dB
            den += dB * rho / xp.maximum(chi[b], 1e-300)
        kap = xp.where(num > 0.0, num / xp.maximum(den, 1e-300),
                       xp.mean(chi, axis=0) / xp.maximum(rho, 1e-300))
        return kap * xp.exp(xp.interp(xp.log(xp.maximum(P, 1e-300)), self.corr[0], self.corr[1]))

    def extract(self, prims, chi, S) -> Dict[str, object]:
        """Extract compact host-NumPy payloads for all four global diagnostic movies."""
        from .backend import to_numpy

        xp = self.xp
        rho, vx, vy, vz, _, P, T = prims[:7]
        kap = self._calibrated_kappa(rho, T, P, chi, S)
        kr = kap * rho
        vr = vx * self._xh + vy * self._yh + vz * self._zh

        sh_ray = (self.n_lat, self.n_lon, self.n_r)
        sh_top = (self.n_lat, self.n_lon)
        kr_r = np.asarray(to_numpy(self._trilin(kr, self._ray_idx)), dtype=np.float64).reshape(sh_ray)
        T_r = np.asarray(to_numpy(self._trilin(T, self._ray_idx)), dtype=np.float64).reshape(sh_ray)
        vr_r = np.asarray(to_numpy(self._trilin(vr, self._ray_idx)), dtype=np.float64).reshape(sh_ray) / 1e5
        kap_t = np.asarray(to_numpy(self._trilin(kap, self._top_idx)), dtype=np.float64).reshape(sh_top)
        P_t = np.asarray(to_numpy(self._trilin(P, self._top_idx)), dtype=np.float64).reshape(sh_top)

        # Radial optical depth integrated inward along each ray (decreasing outward with ir)
        tau = np.empty_like(kr_r)
        tau[:, :, -1] = np.maximum(kap_t * P_t / self.g_top, 1e-300)
        dtau = 0.5 * (kr_r[:, :, 1:] + kr_r[:, :, :-1]) * self.dr
        tau[:, :, :-1] = tau[:, :, -1:] + np.cumsum(dtau[:, :, ::-1], axis=-1)[:, :, ::-1]
        lt_r = np.log10(np.maximum(tau, 1e-300))

        # 1. Spherical optical-depth tomography slices (4 levels)
        tomo_slices = []
        r_tau1_R1 = None
        T_tau1 = None
        nr = self.n_r
        rr_R1 = self.rr_R1
        for L, desc in TOMO_LEVELS_GLOBAL:
            cnt = np.sum(lt_r > L, axis=-1)
            k = np.clip(cnt - 1, 0, nr - 2)
            l0 = np.take_along_axis(lt_r, k[..., None], axis=-1)[..., 0]
            l1 = np.take_along_axis(lt_r, (k + 1)[..., None], axis=-1)[..., 0]
            denom = np.where(l0 - l1 != 0.0, l0 - l1, 1.0)
            w = np.clip((l0 - L) / denom, 0.0, 1.0)
            reached = (cnt >= 1) & (cnt <= nr - 1)
            T0 = np.take_along_axis(T_r, k[..., None], axis=-1)[..., 0]
            T1 = np.take_along_axis(T_r, (k + 1)[..., None], axis=-1)[..., 0]
            v0 = np.take_along_axis(vr_r, k[..., None], axis=-1)[..., 0]
            v1 = np.take_along_axis(vr_r, (k + 1)[..., None], axis=-1)[..., 0]
            T_s = np.where(reached, T0 + w * (T1 - T0), np.nan)
            vr_s = np.where(reached, v0 + w * (v1 - v0), np.nan)
            r_s = np.where(reached, rr_R1[k] + w * (rr_R1[k + 1] - rr_R1[k]), np.nan)
            tomo_slices.append({"L": L, "desc": desc, "T": T_s, "vr": vr_s, "r_R1": r_s})
            if L == 0.0:
                r_tau1_R1 = r_s
                T_tau1 = T_s

        # 2. 3D spherical octant cutaway + corrugated tau_Ross = 1 photosphere
        jmid = self.N // 2
        cube = {
            "lat": self.lat.copy(),
            "lon": self.lon.copy(),
            "r_tau1_R1": r_tau1_R1.copy(),
            "T_tau1": T_tau1.copy(),
            "c_r1": self.c_r1.copy(),
            "T_xy": np.array(to_numpy(T[:, :, jmid]), dtype=np.float64),
            "T_xz": np.array(to_numpy(T[:, jmid, :]), dtype=np.float64),
            "T_yz": np.array(to_numpy(T[jmid, :, :]), dtype=np.float64),
            "r_core_R1": self.r_core / self.R1,
            "r_max_R1": float(rr_R1[-1]),
        }

        # 3. 2D T - log10(tau_Ross) phase-space histogram (solid-angle weighted across all radial rays)
        n_ray = self.n_lat * self.n_lon
        lt_f = lt_r.reshape(n_ray, nr)
        T_f = T_r.reshape(n_ray, nr)
        vr_f = vr_r.reshape(n_ray, nr)
        w_f = self.w_ang.reshape(n_ray)
        ray_ids = np.arange(n_ray)

        lt_grid = self.lt_grid
        T_bins = self.T_bins
        n_lt = len(lt_grid)
        H2d = np.zeros((len(T_bins) - 1, n_lt), dtype=np.float64)
        T_mean = np.full(n_lt, np.nan)
        T_std = np.full(n_lt, np.nan)
        T_up = np.full(n_lt, np.nan)
        T_dn = np.full(n_lt, np.nan)
        min_n = max(10, int(0.01 * n_ray))

        for i, L in enumerate(lt_grid):
            cnt = np.sum(lt_f > L, axis=1)
            ok = (cnt >= 1) & (cnt <= nr - 1)
            if np.count_nonzero(ok) < min_n:
                continue
            k = np.clip(cnt[ok] - 1, 0, nr - 2)
            r_ok = ray_ids[ok]
            l0 = lt_f[r_ok, k]
            l1 = lt_f[r_ok, k + 1]
            w = np.clip((l0 - L) / np.where(l0 - l1 != 0.0, l0 - l1, 1.0), 0.0, 1.0)
            Ti = T_f[r_ok, k] + w * (T_f[r_ok, k + 1] - T_f[r_ok, k])
            vri = vr_f[r_ok, k] + w * (vr_f[r_ok, k + 1] - vr_f[r_ok, k])
            wi = w_f[r_ok]
            wsum = float(np.sum(wi))
            if wsum <= 0.0:
                continue
            H2d[:, i], _ = np.histogram(Ti, bins=T_bins, weights=wi)
            tm = float(np.sum(wi * Ti) / wsum)
            T_mean[i] = tm
            T_std[i] = float(np.sqrt(max(float(np.sum(wi * (Ti - tm) ** 2) / wsum), 0.0)))
            up = vri > 0.0
            dn = vri < 0.0
            if np.count_nonzero(up) >= min_n:
                T_up[i] = float(np.sum(wi[up] * Ti[up]) / np.sum(wi[up]))
            if np.count_nonzero(dn) >= min_n:
                T_dn[i] = float(np.sum(wi[dn] * Ti[dn]) / np.sum(wi[dn]))

        col_max = np.max(H2d, axis=0, keepdims=True)
        H_norm = np.where(col_max > 0.0, H2d / np.maximum(col_max, 1e-30), 0.0)
        phase = {
            "lt_grid": lt_grid,
            "T_bins": T_bins,
            "H_norm": H_norm.astype(np.float32),
            "T_mean": T_mean,
            "T_std": T_std,
            "T_up": T_up,
            "T_dn": T_dn,
            "ref_lt": self.ref_lt,
            "ref_T": self.ref_T,
        }
        return {"tomo": tomo_slices, "cube": cube, "phase": phase}


def _weighted_stats(arr: np.ndarray, w: np.ndarray) -> Tuple[float, float]:
    """Solid-angle-weighted mean and standard deviation ignoring NaNs."""
    ok = np.isfinite(arr)
    if not np.any(ok):
        return float("nan"), float("nan")
    wk = w[ok]
    ws = float(np.sum(wk))
    if ws <= 0.0:
        return float("nan"), float("nan")
    m = float(np.sum(wk * arr[ok]) / ws)
    sd = float(np.sqrt(max(float(np.sum(wk * (arr[ok] - m) ** 2) / ws), 0.0)))
    return m, sd


def _sample_2d_uniform(a: np.ndarray, c: np.ndarray, xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
    """Bicubic spline interpolation of a 2D array a(ix, iy) defined on uniform grid c x c."""
    from scipy.ndimage import map_coordinates

    n = len(c)
    dx = float(c[1] - c[0])
    ux = np.clip((xq - float(c[0])) / dx, 0.0, n - 1.0)
    uy = np.clip((yq - float(c[0])) / dx, 0.0, n - 1.0)
    return map_coordinates(a, [ux, uy], order=3, mode="nearest")


def _wrap_sphere(lat: np.ndarray, lon: np.ndarray, field: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Close a (n_lat, n_lon) spherical array seamlessly at both poles (-pi/2, +pi/2) and the dateline (-pi, +pi)."""
    lat_w = np.concatenate([[-0.5 * math.pi], lat, [0.5 * math.pi]])
    lon_w = np.concatenate([[-math.pi], lon, [math.pi]])
    south = float(np.nanmean(field[0]))
    north = float(np.nanmean(field[-1]))
    f_mid = np.vstack([np.full((1, field.shape[1]), south), field, np.full((1, field.shape[1]), north)])
    seam = 0.5 * (f_mid[:, 0:1] + f_mid[:, -1:])
    f_w = np.hstack([seam, f_mid, seam])
    return lat_w, lon_w, f_w


def _interp_sphere(lat_w: np.ndarray, lon_w: np.ndarray, f_w: np.ndarray,
                   lat_q: np.ndarray, lon_q: np.ndarray) -> np.ndarray:
    """Bicubic spline interpolation on the wrapped (lat_w, lon_w) sphere for arbitrary query arrays (lat_q, lon_q)."""
    from scipy.ndimage import map_coordinates

    lq = np.clip(lat_q, -0.5 * math.pi, 0.5 * math.pi)
    pq = (lon_q + math.pi) % (2.0 * math.pi) - math.pi
    u_lat = np.interp(lq, lat_w, np.arange(len(lat_w), dtype=np.float64))
    u_lon = np.interp(pq, lon_w, np.arange(len(lon_w), dtype=np.float64))
    return map_coordinates(f_w, [u_lat, u_lon], order=3, mode="nearest")


def _smooth_mollweide(lat: np.ndarray, lon: np.ndarray, field: np.ndarray,
                      n_lat_out: int = 108, n_lon_out: int = 216,
                      sigma: Tuple[float, float] = (0.75, 0.90)) -> np.ndarray:
    """Visual-only periodic-in-longitude smoothing + bicubic upsampling for Mollweide maps, preserving NaN masks."""
    from scipy.ndimage import gaussian_filter

    arr = np.asarray(field, dtype=np.float64)
    ok = np.isfinite(arr)
    if np.count_nonzero(ok) < 4:
        return np.full((n_lat_out, n_lon_out), np.nan, dtype=np.float64)
    valid = ok.astype(np.float64)
    num = gaussian_filter(np.where(ok, arr, 0.0), sigma=sigma, mode=("nearest", "wrap"))
    den = gaussian_filter(valid, sigma=sigma, mode=("nearest", "wrap"))
    sm = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)
    fill = float(np.nanmean(sm)) if np.any(np.isfinite(sm)) else 0.0
    sm_filled = np.where(np.isfinite(sm), sm, fill)

    lat_w, lon_w, f_w = _wrap_sphere(lat, lon, sm_filled)
    _, _, v_w = _wrap_sphere(lat, lon, valid)
    dlat = math.pi / n_lat_out
    dlon = 2.0 * math.pi / n_lon_out
    la_q = np.linspace(-0.5 * math.pi + 0.5 * dlat, 0.5 * math.pi - 0.5 * dlat, n_lat_out)
    lo_q = np.linspace(-math.pi + 0.5 * dlon, math.pi - 0.5 * dlon, n_lon_out)
    LA, LO = np.meshgrid(la_q, lo_q, indexing="ij")
    f_hi = _interp_sphere(lat_w, lon_w, f_w, LA, LO)
    v_hi = _interp_sphere(lat_w, lon_w, v_w, LA, LO)
    return np.where(v_hi >= 0.5, f_hi, np.nan)


def render_tomography_global_frame(
    path: str,
    t: float,
    tomo_slices: Sequence[dict],
    lat: np.ndarray,
    lon: np.ndarray,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 86400.0,
    t_unit: str = "d",
    subtitle: str = "",
) -> None:
    """Global Movie 1: Full-sphere Mollweide maps of T (top) and v_r (bottom) on 4 constant log10 tau_Ross shells."""
    th = _DARK_THEME
    n_lat, n_lon = len(lat), len(lon)
    n_lat_hi, n_lon_hi = 108, 216
    lat_edges = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_lat_hi + 1)
    lon_edges = np.linspace(-math.pi, math.pi, n_lon_hi + 1)
    w_ang = np.cos(lat)[:, None] * np.ones((1, n_lon), dtype=np.float64)

    with plt.rc_context(_rc_theme(dark=True, font_size=12)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])
        n_col = len(tomo_slices)
        left, right, bottom, top = 0.55, 14.88, 0.58, 7.12
        hgap, vgap = 0.72, 0.85
        w = (right - left - (n_col - 1) * hgap) / max(n_col, 1)
        h = (top - bottom - vgap) / 2.0

        for col, sl in enumerate(tomo_slices):
            L = float(sl["L"])
            desc = sl["desc"]
            T_s = np.asarray(sl["T"], dtype=np.float64)
            vr_s = np.asarray(sl["vr"], dtype=np.float64)
            r_s = np.asarray(sl["r_R1"], dtype=np.float64)
            r_mean, _ = _weighted_stats(r_s, w_ang)
            t_mean, t_rms = _weighted_stats(T_s, w_ang)
            vr2_mean, _ = _weighted_stats(vr_s * vr_s, w_ang)
            vr_rms = math.sqrt(max(vr2_mean, 0.0)) if math.isfinite(vr2_mean) else float("nan")
            x0 = left + col * (w + hgap)

            # Top row: Temperature on constant-tau sphere
            ax = fig.add_axes([x0 / 16.0, (bottom + h + vgap) / 9.0, w / 16.0, h / 9.0], projection="mollweide")
            ax.set_facecolor(th["panel_bg"])
            fin_T = T_s[np.isfinite(T_s)]
            if fin_T.size >= 4:
                vmin_t, vmax_t = np.percentile(fin_T, [1.5, 98.5])
            else:
                vmin_t, vmax_t = 2000.0, 4000.0
            if not (math.isfinite(vmin_t) and math.isfinite(vmax_t)) or vmax_t <= vmin_t + 1.0:
                c0 = t_mean if math.isfinite(t_mean) else 3000.0
                vmin_t, vmax_t = c0 - 50.0, c0 + 50.0
            T_plot = _smooth_mollweide(lat, lon, T_s, n_lat_hi, n_lon_hi)
            im = ax.pcolormesh(lon_edges, lat_edges, T_plot, cmap="magma", vmin=vmin_t, vmax=vmax_t,
                               shading="flat", rasterized=True)
            ax.grid(True, color="#FFFFFF", lw=0.35, alpha=0.25)
            ax.set_xticks(np.deg2rad([-120.0, -60.0, 0.0, 60.0, 120.0]))
            ax.set_yticks(np.deg2rad([-60.0, -30.0, 0.0, 30.0, 60.0]))
            ax.set_xticklabels([])
            if col == 0:
                ax.tick_params(axis="y", labelsize=9.0, colors=th["sub_fg"])
            else:
                ax.set_yticklabels([])
            r_txt = f"{r_mean:.2f} $R_1$" if math.isfinite(r_mean) else "n/a"
            ax.set_title(rf"$\log_{{10}}\,\tau_\mathrm{{Ross}} = {L:+.0f}$  ($\langle r\rangle = $ {r_txt})"
                         + f"\n{desc}", fontsize=11.0, pad=10)
            if math.isfinite(t_mean):
                ax.text(0.5, -0.14, rf"$\langle T\rangle = {t_mean:.0f} \pm {t_rms:.0f}$ K",
                        transform=ax.transAxes, ha="center", va="top", fontsize=9.8, color=th["fg"])
            bx0, by0, bw, bh = ax.get_position().bounds
            cax = fig.add_axes([bx0 + bw + 0.08 / 16.0, by0 + 0.05 * bh, 0.14 / 16.0, 0.90 * bh])
            cb = fig.colorbar(im, cax=cax)
            cb.outline.set_edgecolor(th["spine_c"]); cb.outline.set_linewidth(0.7)
            cb.ax.tick_params(labelsize=8.8)
            if col == n_col - 1:
                cb.set_label("$T$ [K]", color=th["fg"])

            # Bottom row: Radial velocity v_r on constant-tau sphere
            ax = fig.add_axes([x0 / 16.0, bottom / 9.0, w / 16.0, h / 9.0], projection="mollweide")
            ax.set_facecolor(th["panel_bg"])
            fin_v = vr_s[np.isfinite(vr_s)]
            vlim = max(float(np.percentile(np.abs(fin_v), 99)), 0.3) if fin_v.size >= 4 else 1.0
            vr_plot = _smooth_mollweide(lat, lon, vr_s, n_lat_hi, n_lon_hi)
            im2 = ax.pcolormesh(lon_edges, lat_edges, vr_plot, cmap="RdBu_r", vmin=-vlim, vmax=vlim,
                                shading="flat", rasterized=True)
            ax.grid(True, color="#FFFFFF", lw=0.35, alpha=0.25)
            ax.set_xticks(np.deg2rad([-120.0, -60.0, 0.0, 60.0, 120.0]))
            ax.set_yticks(np.deg2rad([-60.0, -30.0, 0.0, 30.0, 60.0]))
            ax.tick_params(axis="x", labelsize=8.5, colors=th["sub_fg"])
            if col == 0:
                ax.tick_params(axis="y", labelsize=9.0, colors=th["sub_fg"])
            else:
                ax.set_yticklabels([])
            v_txt = f"{vr_rms:.2f}" if math.isfinite(vr_rms) else "n/a"
            ax.set_title(rf"$v_r$ at $\log_{{10}}\,\tau = {L:+.0f}$  ($v_{{r,\mathrm{{rms}}}} = {v_txt}$ km s$^{{-1}}$)",
                         fontsize=11.0, pad=10)
            bx0, by0, bw, bh = ax.get_position().bounds
            cax2 = fig.add_axes([bx0 + bw + 0.08 / 16.0, by0 + 0.05 * bh, 0.14 / 16.0, 0.90 * bh])
            cb2 = fig.colorbar(im2, cax=cax2)
            cb2.outline.set_edgecolor(th["spine_c"]); cb2.outline.set_linewidth(0.7)
            cb2.ax.tick_params(labelsize=8.8)
            if col == n_col - 1:
                cb2.set_label(r"$v_r$ [km s$^{-1}$]", color=th["fg"])

        _title(fig, f"{title}   spherical tomography", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        fig.savefig(path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_cutaway_global_frame(
    path: str,
    t: float,
    cube: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 86400.0,
    t_unit: str = "d",
    subtitle: str = "",
) -> None:
    """Global Movie 2: 3D octant cutaway sphere (log T interior + tau=1 shell) + 3D corrugated tau_Ross = 1 star."""
    th = _DARK_THEME
    lat = np.asarray(cube["lat"], dtype=np.float64)
    lon = np.asarray(cube["lon"], dtype=np.float64)
    r_tau1 = np.asarray(cube["r_tau1_R1"], dtype=np.float64).copy()
    T_tau1 = np.maximum(np.asarray(cube["T_tau1"], dtype=np.float64).copy(), 1.0)
    c_r1 = np.asarray(cube["c_r1"], dtype=np.float64)
    T_xy = np.maximum(np.asarray(cube["T_xy"], dtype=np.float64), 1.0)
    T_xz = np.maximum(np.asarray(cube["T_xz"], dtype=np.float64), 1.0)
    T_yz = np.maximum(np.asarray(cube["T_yz"], dtype=np.float64), 1.0)
    r_core = float(cube["r_core_R1"])
    r_max = float(cube["r_max_R1"])

    # Fill any unreached rays cleanly so 3D surfaces remain smooth and finite
    for arr, fb in ((r_tau1, min(1.0, r_max)), (T_tau1, 3000.0)):
        bad = ~np.isfinite(arr)
        if bad.any():
            arr[bad] = float(np.nanmean(arr)) if (~bad).any() else fb
    r_tau1 = np.clip(r_tau1, max(r_core * 0.5, 0.05), r_max)

    # Statistics and color limits stay on the unsmoothed simulation data
    w_ang = np.cos(lat)[:, None] * np.ones((1, len(lon)), dtype=np.float64)
    r_mean, _ = _weighted_stats(r_tau1, w_ang)
    ptp_r = float(np.max(r_tau1) - np.min(r_tau1))

    # Visual-only periodic-in-longitude smoothing for smooth 3D rendering
    from scipy.ndimage import gaussian_filter

    r_sm = np.clip(gaussian_filter(r_tau1, sigma=(0.9, 1.1), mode=("nearest", "wrap")),
                   max(r_core * 0.5, 0.05), r_max)
    T_sm = np.maximum(gaussian_filter(T_tau1, sigma=(0.75, 0.9), mode=("nearest", "wrap")), 1.0)
    lat_w, lon_w, r_w = _wrap_sphere(lat, lon, r_sm)
    _, _, Ts_w = _wrap_sphere(lat, lon, T_sm)

    # Color scales: afmhot for tau=1 photosphere T, log magma for interior cutaway slices
    tv0, tv1 = np.percentile(T_tau1, [1.5, 98.5])
    if not (math.isfinite(tv0) and math.isfinite(tv1)) or tv1 <= tv0 + 1.0:
        cm = float(np.mean(T_tau1))
        tv0, tv1 = cm - 50.0, cm + 50.0
    norm_Ts = plt.Normalize(vmin=tv0, vmax=tv1)

    lT_xy = gaussian_filter(np.log(T_xy), sigma=0.6)
    lT_xz = gaussian_filter(np.log(T_xz), sigma=0.6)
    lT_yz = gaussian_filter(np.log(T_yz), sigma=0.6)

    # Polar interior cutaway meshes (watertight to the removed front octant: x > 0, y < 0, z > 0)
    n_rc, n_ac = 72, 56
    s_rad = np.linspace(0.0, 1.0, n_rc)[:, None]

    # 1) z = 0 plane, quadrant x >= 0, y <= 0 (lon in [-pi/2, 0], lat = 0)
    phi_xy = np.linspace(-0.5 * math.pi, 0.0, n_ac)
    rb_xy = _interp_sphere(lat_w, lon_w, r_w, np.zeros_like(phi_xy), phi_xy)
    r_xy = s_rad * rb_xy[None, :]
    X_xy, Y_xy, Z_xy = r_xy * np.cos(phi_xy)[None, :], r_xy * np.sin(phi_xy)[None, :], np.zeros_like(r_xy)
    T_cut_xy = np.exp(_sample_2d_uniform(lT_xy, c_r1, X_xy, Y_xy))

    # 2) y = 0 plane, quadrant x >= 0, z >= 0 (lat in [0, pi/2], lon = 0)
    th_xz = np.linspace(0.0, 0.5 * math.pi, n_ac)
    rb_xz = _interp_sphere(lat_w, lon_w, r_w, th_xz, np.zeros_like(th_xz))
    r_xz = s_rad * rb_xz[None, :]
    X_xz, Y_xz, Z_xz = r_xz * np.cos(th_xz)[None, :], np.zeros_like(r_xz), r_xz * np.sin(th_xz)[None, :]
    T_cut_xz = np.exp(_sample_2d_uniform(lT_xz, c_r1, X_xz, Z_xz))

    # 3) x = 0 plane, quadrant y <= 0, z >= 0 (lat in [0, pi/2], lon = -pi/2)
    th_yz = np.linspace(0.0, 0.5 * math.pi, n_ac)
    rb_yz = _interp_sphere(lat_w, lon_w, r_w, th_yz, np.full_like(th_yz, -0.5 * math.pi))
    r_yz = s_rad * rb_yz[None, :]
    X_yz, Y_yz, Z_yz = np.zeros_like(r_yz), -r_yz * np.cos(th_yz)[None, :], r_yz * np.sin(th_yz)[None, :]
    T_cut_yz = np.exp(_sample_2d_uniform(lT_yz, c_r1, Y_yz, Z_yz))

    T_int_all = np.concatenate([T_cut_xy.ravel(), T_cut_xz.ravel(), T_cut_yz.ravel()])
    T_lo = max(float(np.percentile(T_int_all, 0.5)), 200.0)
    T_hi = max(float(np.percentile(T_int_all, 99.8)), T_lo * 1.2)
    norm_T = LogNorm(vmin=T_lo, vmax=T_hi)

    def _sphere_patch(la_1d, lo_1d):
        LA, LO = np.meshgrid(la_1d, lo_1d, indexing="ij")
        R = _interp_sphere(lat_w, lon_w, r_w, LA, LO)
        Ts = _interp_sphere(lat_w, lon_w, Ts_w, LA, LO)
        X = R * np.cos(LA) * np.cos(LO)
        Y = R * np.cos(LA) * np.sin(LO)
        Z = R * np.sin(LA)
        return X, Y, Z, Ts

    lim = max(float(np.max(r_tau1)) * 1.06, 1.05)

    with plt.rc_context(_rc_theme(dark=True, font_size=12)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])

        # --- Left: 3D Octant Cutaway Sphere ---
        ax1 = fig.add_axes([0.005, 0.04, 0.48, 0.78], projection="3d", facecolor=th["bg"], computed_zorder=False)
        ax1.set_facecolor(th["bg"])

        # Outer photosphere shell minus front octant (x > 0, y < 0, z > 0)
        Xs, Ys, Zs, Tss = _sphere_patch(np.linspace(-0.5 * math.pi, 0.0, 56), np.linspace(-math.pi, math.pi, 160))
        _fast_surface(ax1, Xs, Ys, Zs, plt.cm.afmhot(norm_Ts(np.clip(_face_avg(Tss), tv0, tv1))), shade=True,
                      zorder=1)
        Xn, Yn, Zn, Tsn = _sphere_patch(np.linspace(0.0, 0.5 * math.pi, 56), np.linspace(0.0, 1.5 * math.pi, 120))
        _fast_surface(ax1, Xn, Yn, Zn, plt.cm.afmhot(norm_Ts(np.clip(_face_avg(Tsn), tv0, tv1))), shade=True,
                      zorder=2)

        # Three watertight interior cutaway quadrant slices
        for Xc, Yc, Zc, Tc in ((X_xy, Y_xy, Z_xy, T_cut_xy),
                               (X_xz, Y_xz, Z_xz, T_cut_xz),
                               (X_yz, Y_yz, Z_yz, T_cut_yz)):
            _fast_surface(ax1, Xc, Yc, Zc, plt.cm.magma(norm_T(np.clip(_face_avg(Tc), T_lo, T_hi))), zorder=4)

        # Cyan tau_Ross = 1 curves & core boundary arcs along the three cut planes
        ax1.plot(X_xy[-1], Y_xy[-1], Z_xy[-1], color=th["tau_c"], lw=2.0, zorder=8)
        ax1.plot(X_xz[-1], Y_xz[-1], Z_xz[-1], color=th["tau_c"], lw=2.0, zorder=8)
        ax1.plot(X_yz[-1], Y_yz[-1], Z_yz[-1], color=th["tau_c"], lw=2.0, zorder=8)
        ax1.plot([0.0, float(rb_xz[0])], [0.0, 0.0], [0.0, 0.0], color="#FFFFFF", lw=0.7, alpha=0.45, zorder=9)
        ax1.plot([0.0, 0.0], [0.0, -float(rb_yz[0])], [0.0, 0.0], color="#FFFFFF", lw=0.7, alpha=0.45, zorder=9)
        ax1.plot([0.0, 0.0], [0.0, 0.0], [0.0, float(rb_xz[-1])], color="#FFFFFF", lw=0.7, alpha=0.45, zorder=9)
        if 0.02 < r_core < lim:
            ang_c = np.linspace(0.0, 0.5 * math.pi, 32)
            core_kw = dict(color="#FFFFFF", ls="--", lw=0.9, alpha=0.7, zorder=7)
            ax1.plot(r_core * np.cos(ang_c), -r_core * np.sin(ang_c), np.zeros_like(ang_c), **core_kw)
            ax1.plot(r_core * np.cos(ang_c), np.zeros_like(ang_c), r_core * np.sin(ang_c), **core_kw)
            ax1.plot(np.zeros_like(ang_c), -r_core * np.cos(ang_c), r_core * np.sin(ang_c), **core_kw)

        ax1.set_box_aspect((1.0, 1.0, 1.0))
        ax1.view_init(elev=24, azim=-48)
        ax1.set_xlim(-lim, lim); ax1.set_ylim(-lim, lim); ax1.set_zlim(-lim, lim)
        ax1.set_xlabel("$x$ [$R_1$]", labelpad=6)
        ax1.set_ylabel("$y$ [$R_1$]", labelpad=6)
        ax1.set_zlabel("$z$ [$R_1$]", labelpad=6)
        for pane in (ax1.xaxis.pane, ax1.yaxis.pane, ax1.zaxis.pane):
            pane.fill = False
            pane.set_edgecolor(th["grid_c"])
        for axis in ("x", "y", "z"):
            ax1.tick_params(axis=axis, colors=th["sub_fg"], labelsize=11)
        ax1.set_title(r"3D Octant Cutaway: $\log T$ interior, $\tau_\mathrm{Ross}=1$ shell (cyan cut)",
                      fontsize=12.0, fontweight="bold", color=th["fg"], pad=4)

        sm_T = plt.cm.ScalarMappable(cmap="magma", norm=norm_T)
        cax1 = fig.add_axes([0.502, 0.16, 0.013, 0.54])
        cb1 = fig.colorbar(sm_T, cax=cax1)
        tks, lbls = _log_T_ticks(T_lo, T_hi)
        cb1.set_ticks(tks); cb1.set_ticklabels(lbls); cb1.minorticks_off()
        cb1.outline.set_edgecolor(th["spine_c"]); cb1.set_label("$T$ [K] (interior)", color=th["fg"])

        # --- Right: Full 3D Corrugated tau_Ross = 1 Photosphere ---
        ax2 = fig.add_axes([0.555, 0.145, 0.39, 0.67], projection="3d", facecolor=th["bg"])
        ax2.set_facecolor(th["bg"])
        Xf, Yf, Zf, Tsf = _sphere_patch(np.linspace(-0.5 * math.pi, 0.5 * math.pi, 108),
                                        np.linspace(-math.pi, math.pi, 180))
        _fast_surface(ax2, Xf, Yf, Zf, plt.cm.afmhot(norm_Ts(np.clip(_face_avg(Tsf), tv0, tv1))), shade=True)
        # Equatorial reference ring at r = R1
        eq = np.linspace(0.0, 2.0 * math.pi, 120)
        ax2.plot(np.cos(eq), np.sin(eq), np.zeros_like(eq), color=th["tau_c"], ls="--", lw=1.0, alpha=0.65, zorder=20)
        ax2.view_init(elev=24, azim=-48)
        ax2.set_box_aspect((1.0, 1.0, 1.0))
        ax2.set_xlim(-lim, lim); ax2.set_ylim(-lim, lim); ax2.set_zlim(-lim, lim)
        ax2.set_xlabel("$x$ [$R_1$]", labelpad=6)
        ax2.set_ylabel("$y$ [$R_1$]", labelpad=6)
        ax2.set_zlabel("$z$ [$R_1$]", labelpad=7)
        for pane in (ax2.xaxis.pane, ax2.yaxis.pane, ax2.zaxis.pane):
            pane.fill = False
            pane.set_edgecolor(th["grid_c"])
        for axis in ("x", "y", "z"):
            ax2.tick_params(axis=axis, colors=th["sub_fg"], labelsize=11)
        ax2.set_title(r"Corrugated $\tau_\mathrm{Ross} = 1$ Photosphere"
                      + f"\n($\\langle R\\rangle = {r_mean:.2f}\\,R_1$, peak-to-valley {ptp_r:.2f} $R_1$; dashed: $R_1$)",
                      fontsize=11.5, fontweight="bold", color=th["fg"], pad=4)

        sm_Ts = plt.cm.ScalarMappable(cmap="afmhot", norm=norm_Ts)
        cax2 = fig.add_axes([0.615, 0.082, 0.28, 0.022])
        cb2 = fig.colorbar(sm_Ts, cax=cax2, orientation="horizontal")
        cb2.outline.set_edgecolor(th["spine_c"])
        cb2.ax.tick_params(labelsize=10)
        cb2.set_label(r"$T(\tau_\mathrm{Ross}=1)$ [K]", color=th["fg"], labelpad=3)

        _title(fig, f"{title}   3D cutaway & optical surface", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        fig.savefig(path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_hovmoller_global_frame(
    path: str,
    t: float,
    r_R1: np.ndarray,
    hov: dict,
    L_in: float,
    r_core_R1: float,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 86400.0,
    t_unit: str = "d",
    subtitle: str = "",
) -> None:
    """Global Movie 3: Time-radius (Hovmöller) evolution of convective luminosity, luminosity balance, and <v_r>(t, r)."""
    th = _DARK_THEME
    tt = np.asarray(hov["t"], dtype=np.float64) / t_unit_s
    L_ref = max(float(L_in), 1e-300)
    L_rad = np.asarray(hov["L_rad"], dtype=np.float64) / L_ref
    L_conv = np.asarray(hov["L_conv"], dtype=np.float64) / L_ref
    L_kin = np.asarray(hov["L_kin"], dtype=np.float64) / L_ref
    L_err = (L_rad + L_conv + L_kin) - 1.0
    Rc_R1 = np.asarray(hov.get("Rc_ratio", np.full_like(tt, np.nan)), dtype=np.float64)
    Rs_R1 = np.asarray(hov.get("R_ratio", np.full_like(tt, np.nan)), dtype=np.float64)
    vr_m = np.asarray(hov["vr_mean"], dtype=np.float64) / 1e5 if "vr_mean" in hov else None
    has_vr = vr_m is not None and np.any(np.isfinite(vr_m))

    with plt.rc_context(_rc_theme(dark=True, font_size=12)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])
        n_rows = 3 if has_vr else 2
        left, right, bottom, top, vgap = 1.15, 14.20, 0.65, 7.42, 0.56
        h = (top - bottom - (n_rows - 1) * vgap) / n_rows
        w = right - left
        axes = [fig.add_axes([left / 16.0, (top - (r + 1) * h - r * vgap) / 9.0, w / 16.0, h / 9.0])
                for r in range(n_rows)]

        def _guides(ax, with_labels: bool = False):
            ax.axhline(1.0, color="white", ls="--", lw=0.6, alpha=0.45)
            ax.axhline(r_core_R1, color="#94A3B8", ls=":", lw=0.8, alpha=0.65,
                       label=r"core radius $r_0$" if with_labels else None)
            if np.any(np.isfinite(Rc_R1)):
                ax.plot(tt, Rc_R1, color=th["tau_c"], lw=1.4,
                        label=r"photosphere $R_c/R_1$" if with_labels else None)
            if np.any(np.isfinite(Rs_R1)):
                ax.plot(tt, Rs_R1, color=th["accent_c"], ls="--", lw=1.1, alpha=0.85,
                        label=r"$R^*/R_1$" if with_labels else None)

        # Panel 0: Convective enthalpy luminosity
        ax = axes[0]
        im1 = ax.pcolormesh(tt, r_R1, L_conv.T, cmap="inferno", vmin=-0.1, vmax=1.25,
                            shading="gouraud", rasterized=True)
        _guides(ax, with_labels=True)
        ax.set_ylabel("radius $r$ [$R_1$]")
        ax.set_title(rf"Convective enthalpy luminosity $L_\mathrm{{enth}}(t, r) / L_\mathrm{{1D}}$  ({len(tt)} samples)",
                     fontsize=12, fontweight="bold", pad=4)
        ax.legend(fontsize=9.5, loc="upper right", ncol=3, framealpha=0.85)
        bx0, by0, bw, bh = ax.get_position().bounds
        c1 = fig.colorbar(im1, cax=fig.add_axes([bx0 + bw + 0.14 / 16.0, by0, 0.22 / 16.0, bh]))
        c1.outline.set_edgecolor(th["spine_c"]); c1.set_label(r"$L_\mathrm{enth} / L_\mathrm{1D}$", color=th["fg"])

        # Panel 1: Total luminosity imbalance
        ax = axes[1]
        im2 = ax.pcolormesh(tt, r_R1, L_err.T, cmap="RdBu_r",
                            norm=TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=0.5),
                            shading="gouraud", rasterized=True)
        _guides(ax, with_labels=False)
        ax.set_ylabel("radius $r$ [$R_1$]")
        ax.set_title(r"Total luminosity imbalance $(L_\mathrm{rad}+L_\mathrm{enth}+L_\mathrm{kin})/L_\mathrm{1D} - 1$  (waves & relaxation)",
                     fontsize=12, fontweight="bold", pad=4)
        bx0, by0, bw, bh = ax.get_position().bounds
        c2 = fig.colorbar(im2, cax=fig.add_axes([bx0 + bw + 0.14 / 16.0, by0, 0.22 / 16.0, bh]))
        c2.outline.set_edgecolor(th["spine_c"]); c2.set_label(r"$L_\mathrm{tot}/L_\mathrm{1D} - 1$", color=th["fg"])

        # Panel 2: Mass-weighted shell radial velocity <rho v_r> / <rho>
        if has_vr:
            ax = axes[2]
            vlim = _sym_limit(vr_m, 98, 0.5)
            im3 = ax.pcolormesh(tt, r_R1, vr_m.T, cmap="coolwarm",
                                vmin=-vlim, vmax=vlim, shading="gouraud", rasterized=True)
            _guides(ax, with_labels=False)
            ax.set_ylabel("radius $r$ [$R_1$]")
            ax.set_title(r"Shell radial velocity $\langle \rho v_r\rangle/\langle\rho\rangle(t, r)$  (pulsations & expansion)",
                         fontsize=12, fontweight="bold", pad=4)
            bx0, by0, bw, bh = ax.get_position().bounds
            c3 = fig.colorbar(im3, cax=fig.add_axes([bx0 + bw + 0.14 / 16.0, by0, 0.22 / 16.0, bh]))
            c3.outline.set_edgecolor(th["spine_c"]); c3.set_label(r"$\langle v_r\rangle$ [km s$^{-1}$]", color=th["fg"])

        x_lo = float(tt[0])
        x_hi = max(float(tt[-1]), x_lo + 1e-6)
        for idx_a, a in enumerate(axes):
            a.set_xlim(x_lo, x_hi)
            a.set_ylim(float(r_R1[0]), float(r_R1[-1]))
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
            if idx_a < n_rows - 1:
                plt.setp(a.get_xticklabels(), visible=False)
            else:
                a.set_xlabel(f"time [{t_unit}]")

        _title(fig, f"{title}   time–radius evolution", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        fig.savefig(path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)



# ====================================================================== additional box-in-a-star movies (5..8)
def render_limb_darkening_frame(
    path: str,
    t: float,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    clv: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 5: Oblique emergent intensity views (mu = 1.0, 0.7, 0.4, 0.2) + center-to-limb darkening & contrast."""
    th = _DARK_THEME
    mus_img = clv["mus_img"]
    imgs = clv["imgs"]
    mus_c = np.asarray(clv["mus_curve"], dtype=np.float64)
    I_means = np.asarray(clv["I_means"], dtype=np.float64)
    I_stds = np.asarray(clv["I_stds"], dtype=np.float64)
    contrasts = np.asarray(clv["contrasts"], dtype=np.float64)
    I1d = clv.get("I1d_curve")
    I0 = max(float(I_means[0]), 1e-300)

    with plt.rc_context(_rc_theme(dark=True, font_size=11.5)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])
        ext_xy = [float(x_mm[0]), float(x_mm[-1]), float(y_mm[0]), float(y_mm[-1])]

        # Top row: 4 oblique intensity images (generous gap above bottom row)
        n_img = len(imgs)
        left, right, top_y, h_img, hgap = 0.72, 15.32, 7.26, 2.78, 0.56
        w_img = (right - left - (n_img - 1) * hgap) / max(n_img, 1)
        for idx, (m, Im) in enumerate(zip(mus_img, imgs)):
            x0 = left + idx * (w_img + hgap)
            ax = fig.add_axes([x0 / 16.0, (top_y - h_img) / 9.0, w_img / 16.0, h_img / 9.0])
            I_rel = np.asarray(Im, dtype=np.float64) / I0
            v0, v1 = np.percentile(I_rel, [1.0, 99.3])
            if not (math.isfinite(v0) and math.isfinite(v1)) or v1 <= v0 + 1e-12:
                v0, v1 = float(np.mean(I_rel)) - 0.1, float(np.mean(I_rel)) + 0.1
            ax.imshow(I_rel.T, origin="lower", extent=ext_xy, cmap="afmhot",
                      interpolation="bicubic", vmin=v0, vmax=v1)
            deg = math.degrees(math.acos(min(max(float(m), 0.0), 1.0)))
            c_pct = 100.0 * float(np.std(Im)) / max(float(np.mean(Im)), 1e-300)
            ax.set_title(rf"$\mu = {m:.1f}$  ($\theta = {deg:.0f}^\circ$)" + "\n"
                         + rf"$\langle I\rangle/I(1)={float(np.mean(I_rel)):.2f}$,  $\delta I_\mathrm{{rms}}={c_pct:.1f}\%$",
                         fontsize=10.8, pad=6)
            ax.set_xlabel("$x$ [Mm]")
            if idx == 0:
                ax.set_ylabel("$y$ [Mm]")
            else:
                ax.tick_params(axis="y", labelleft=False)

        # Bottom-left: Bolometric CLV curve
        ax_clv = fig.add_axes([0.96 / 16.0, 0.68 / 9.0, 6.42 / 16.0, 2.62 / 9.0])
        ax_clv.fill_between(mus_c, (I_means - I_stds) / I0, (I_means + I_stds) / I0,
                            color=th["accent_c"], alpha=0.22, label=r"3D $\pm 1\sigma$ spatial spread")
        ax_clv.plot(mus_c, I_means / I0, "o-", color=th["accent_c"], lw=2.2, ms=5.0,
                    label=r"3D $\langle I(\mu)\rangle / \langle I(1)\rangle$")
        if I1d is not None and len(I1d) == len(mus_c):
            ax_clv.plot(mus_c, I1d, "--", color=th["vrms_c"], lw=2.0, label="1D SPHERA reference CLV")
        ax_clv.invert_xaxis()
        ax_clv.set_xlabel(r"viewing angle $\mu = \cos\theta$  (center $\rightarrow$ limb)")
        ax_clv.set_ylabel(r"$I(\mu) / I(\mu=1)$")
        ax_clv.set_title("Bolometric Center-to-Limb Darkening", fontsize=11.8, fontweight="bold", pad=6)
        ax_clv.grid(color=th["grid_c"], lw=0.6, alpha=0.6)
        for sp in ("top", "right"):
            ax_clv.spines[sp].set_visible(False)
        ax_clv.legend(fontsize=9.8, loc="lower left", framealpha=0.88)

        # Bottom-right: Granulation contrast vs mu
        ax_c = fig.add_axes([8.66 / 16.0, 0.68 / 9.0, 6.66 / 16.0, 2.62 / 9.0])
        ax_c.plot(mus_c, contrasts, "s-", color=th["tau_c"], lw=2.2, ms=5.5,
                  label=r"granulation contrast $\delta I_\mathrm{rms}(\mu)$")
        ax_c.fill_between(mus_c, 0.0, contrasts, color=th["tau_c"], alpha=0.14)
        ax_c.invert_xaxis()
        ax_c.set_ylim(bottom=0.0)
        ax_c.set_xlabel(r"viewing angle $\mu = \cos\theta$  (center $\rightarrow$ limb)")
        ax_c.set_ylabel(r"RMS intensity contrast $\delta I_\mathrm{rms}$ [%]")
        ax_c.set_title("Center-to-Limb Granulation Contrast (3D corrugated limb effect)",
                       fontsize=11.8, fontweight="bold", pad=6)
        ax_c.grid(color=th["grid_c"], lw=0.6, alpha=0.6)
        for sp in ("top", "right"):
            ax_c.spines[sp].set_visible(False)
        ax_c.legend(fontsize=9.8, loc="best", framealpha=0.88)

        _title(fig, f"{title}   center-to-limb darkening", t, t_unit_s, t_unit, teff_now, teff_in, subtitle, dark=True)
        fig.savefig(path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_shocks_vorticity_frame(
    path: str,
    t: float,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    z_mm: np.ndarray,
    shk: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 6: Mach number, shock compression -div(v), surface vorticity omega_z, and turbulent pressure support."""
    th = _DARK_THEME
    m_xz = np.asarray(shk["m_xz"], dtype=np.float64)
    comp_xz = np.asarray(shk["comp_xz"], dtype=np.float64)
    om_tau1 = np.asarray(shk["om_tau1"], dtype=np.float64)
    z_tau1_xz = np.asarray(shk["z_tau1_xz"], dtype=np.float64)
    m_mean = np.asarray(shk["m_mean"], dtype=np.float64)
    m_p95 = np.asarray(shk["m_p95"], dtype=np.float64)
    m_max = np.asarray(shk["m_max"], dtype=np.float64)
    pt_pg = np.asarray(shk["pt_pg"], dtype=np.float64)
    pt_iso = np.asarray(shk["pt_iso"], dtype=np.float64)

    # Adaptive power-of-10 scaling for -div(v) and omega_z so axis labels stay clean across dwarfs & giants
    c_raw = _sym_limit(comp_xz, 98.5, 1e-8)
    c_exp = int(math.floor(math.log10(c_raw)))
    c_scale = 10.0 ** c_exp
    o_raw = _sym_limit(om_tau1, 98.5, 1e-8)
    o_exp = int(math.floor(math.log10(o_raw)))
    o_scale = 10.0 ** o_exp

    with plt.rc_context(_rc_theme(dark=True, font_size=11.5)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])

        # Top-left: Mach number (y = 0)
        ax = fig.add_axes([0.92 / 16.0, 4.46 / 9.0, 5.95 / 16.0, 2.94 / 9.0])
        m_hi = max(float(np.nanpercentile(m_xz, 99.5)) if np.any(np.isfinite(m_xz)) else 1.5, 1.5)
        im = ax.pcolormesh(x_mm, z_mm, m_xz, cmap="inferno", vmin=0.0, vmax=m_hi, shading="gouraud", rasterized=True)
        if np.any(np.isfinite(m_xz)) and float(np.nanmax(m_xz)) >= 1.0:
            ax.contour(x_mm, z_mm, m_xz, levels=[1.0], colors=[th["tau_c"]], linewidths=1.35)
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color="white", ls="--", lw=1.1, alpha=0.85)
        ax.set_ylabel("height $z$ [Mm]")
        ax.set_title(r"Mach number $\mathrm{Ma} = |\mathbf{v}|/c_s$, $y=0$  (cyan: $\mathrm{Ma}=1$; dashed: $\tau=1$)",
                     fontsize=10.8, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([6.98 / 16.0, 4.46 / 9.0, 0.17 / 16.0, 2.94 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"$\mathrm{Ma}$", color=th["fg"])

        # Top-right: Shock compression -div(v) (y = 0)
        ax = fig.add_axes([8.62 / 16.0, 4.46 / 9.0, 5.95 / 16.0, 2.94 / 9.0])
        c_pl = comp_xz / c_scale
        clim = c_raw / c_scale
        im = ax.pcolormesh(x_mm, z_mm, c_pl, cmap="RdBu_r", vmin=-clim, vmax=clim, shading="gouraud", rasterized=True)
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color=th["tau_c"], ls="--", lw=1.1, alpha=0.9)
        ax.set_title(r"Shock compression $-\nabla\cdot\mathbf{v}$, $y=0$  (red = shocks, blue = expansion)",
                     fontsize=10.8, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([14.68 / 16.0, 4.46 / 9.0, 0.17 / 16.0, 2.94 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"])
        cb.set_label(rf"$-\nabla\cdot\mathbf{{v}}$ [$10^{{{c_exp}}}$ s$^{{-1}}$]", color=th["fg"])

        # Bottom-left: Vertical vorticity omega_z on tau_Ross = 1
        ax = fig.add_axes([0.92 / 16.0, 0.68 / 9.0, 2.90 / 16.0, 2.86 / 9.0])
        om_pl = om_tau1 / o_scale
        olim = o_raw / o_scale
        im = ax.imshow(om_pl.T, origin="lower", extent=[float(x_mm[0]), float(x_mm[-1]), float(y_mm[0]), float(y_mm[-1])],
                       cmap="PuOr_r", interpolation="bicubic", vmin=-olim, vmax=olim)
        ax.set_xlabel("$x$ [Mm]"); ax.set_ylabel("$y$ [Mm]")
        ax.set_title(r"Vorticity $\omega_z$ at $\tau_\mathrm{Ross}=1$" + "\n(intergranular vortex tubes)",
                     fontsize=10.5, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([3.92 / 16.0, 0.68 / 9.0, 0.16 / 16.0, 2.86 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"])
        cb.set_label(rf"$\omega_z$ [$10^{{{o_exp}}}$ s$^{{-1}}$]", color=th["fg"])

        # Bottom-middle: Mach number vs height (generous margin right of vorticity colorbar)
        ax = fig.add_axes([5.72 / 16.0, 0.68 / 9.0, 4.18 / 16.0, 2.86 / 9.0])
        ax.fill_betweenx(z_mm, m_mean, m_p95, color=th["accent_c"], alpha=0.22, label="mean to 95th pct")
        ax.plot(m_mean, z_mm, color=th["accent_c"], lw=2.0, label=r"$\langle\mathrm{Ma}\rangle$")
        ax.plot(m_max, z_mm, color=th["teff_c"], ls="--", lw=1.4, label=r"$\max\,\mathrm{Ma}$")
        ax.axvline(1.0, color=th["tau_c"], ls=":", lw=1.3, label="sonic (Ma = 1)")
        ax.axhline(0.0, color="white", ls="--", lw=0.7, alpha=0.5)
        ax.set_xlabel("Mach number"); ax.set_ylabel("height $z$ [Mm]")
        ax.set_title("Mach Number vs. Height", fontsize=11.0, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.5, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=9.0, loc="lower right", framealpha=0.88)

        # Bottom-right: Turbulent pressure support
        ax = fig.add_axes([11.05 / 16.0, 0.68 / 9.0, 4.25 / 16.0, 2.86 / 9.0])
        ax.plot(100.0 * pt_pg, z_mm, color=th["vrms_c"], lw=2.1, label=r"vertical $\langle\rho v_z^2\rangle/\langle P\rangle$")
        ax.plot(100.0 * pt_iso, z_mm, color=th["vz_c"], ls="--", lw=1.6, label=r"isotropic $\langle\rho v^2\rangle/3\langle P\rangle$")
        ax.axhline(0.0, color="white", ls="--", lw=0.7, alpha=0.5)
        ax.set_xlabel(r"$P_\mathrm{turb} / P_\mathrm{gas}$ [%]"); ax.set_ylabel("height $z$ [Mm]")
        ax.set_title("Turbulent Pressure Support", fontsize=11.0, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.5, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=9.0, loc="lower right", framealpha=0.88)

        _title(fig, f"{title}   shocks, Mach & vorticity", t, t_unit_s, t_unit, teff_now, teff_in, subtitle, dark=True)
        fig.savefig(path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_power_spectrum_frame(
    path: str,
    t: float,
    z_mm: np.ndarray,
    pwr: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 7: Granulation & KE power spectra, scale vs. depth spectrogram, filling factor & photospheric v_z PDF."""
    th = _DARK_THEME
    k_cen = np.asarray(pwr["k_cen"], dtype=np.float64)
    P_I = np.asarray(pwr["P_I"], dtype=np.float64)
    P_v = np.asarray(pwr["P_v"], dtype=np.float64)
    E_kz = np.asarray(pwr["E_kz"], dtype=np.float64)
    f_up = np.asarray(pwr["f_up"], dtype=np.float64)
    vz_tau1 = np.asarray(pwr["vz_tau1"], dtype=np.float64)
    lam_mm = 2.0 * math.pi / np.maximum(k_cen, 1e-30)

    with plt.rc_context(_rc_theme(dark=True, font_size=11.5)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])

        # Top-left: 1D power spectra + Kolmogorov k^-5/3
        ax = fig.add_axes([0.96 / 16.0, 4.52 / 9.0, 6.40 / 16.0, 2.86 / 9.0])
        ok = (P_v > 0.0) & (P_I > 0.0)
        if np.count_nonzero(ok) >= 2:
            kc = k_cen[ok]
            pv_n = P_v[ok] / max(float(np.max(P_v[ok])), 1e-300)
            pi_n = P_I[ok] / max(float(np.max(P_I[ok])), 1e-300)
            ax.loglog(kc, pv_n, "o-", color=th["vrms_c"], lw=2.0, ms=3.5, label=r"KE spectrum $E_k(k)$ at $z=0$")
            ax.loglog(kc, pi_n, "s-", color=th["accent_c"], lw=1.8, ms=3.2, label=r"Intensity power $P_I(k)$")
            i_pk = int(np.argmax(kc * pi_n))
            k_pk = float(kc[i_pk])
            lam_pk = 2.0 * math.pi / k_pk
            k_kol = kc[(kc >= k_pk) & (kc <= 0.45 * float(kc[-1]))]
            if len(k_kol) >= 2:
                y0_k = max(float(pv_n[i_pk]), float(pi_n[i_pk])) * 1.15
                ax.loglog(k_kol, y0_k * (k_kol / k_kol[0]) ** (-5.0 / 3.0), "--", color="white", lw=1.3, alpha=0.8,
                          label=r"Kolmogorov $k^{-5/3}$")
            ax.axvline(k_pk, color=th["tau_c"], ls=":", lw=1.3, label=rf"peak granule $\Lambda \approx {lam_pk:.3g}$ Mm")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"horizontal wavenumber $k = 2\pi / \Lambda$ [Mm$^{-1}$]")
        ax.set_ylabel("normalized power $P(k)$")
        ax.set_title("Photospheric Granulation & Kinetic Energy Power Spectra", fontsize=11.3, fontweight="bold", pad=6)
        ax.grid(color=th["grid_c"], which="major", lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=9.3, loc="lower left", framealpha=0.88)

        # Top-right: Scale-vs-depth spectrogram
        ax = fig.add_axes([8.62 / 16.0, 4.52 / 9.0, 6.08 / 16.0, 2.86 / 9.0])
        im = ax.pcolormesh(lam_mm[::-1], z_mm, E_kz[:, ::-1], cmap="magma", vmin=0.0, vmax=1.0,
                           shading="gouraud", rasterized=True)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.axhline(0.0, color=th["tau_c"], ls="--", lw=1.0, alpha=0.85)
        ax.set_xlabel(r"horizontal wavelength $\Lambda = 2\pi/k$ [Mm]")
        ax.set_ylabel("height $z$ [Mm]")
        ax.set_title(r"Convective Scale vs. Depth  ($k\,E_k(k, z)$, normalized per layer)",
                     fontsize=11.3, fontweight="bold", pad=6)
        cb = fig.colorbar(im, cax=fig.add_axes([14.80 / 16.0, 4.52 / 9.0, 0.18 / 16.0, 2.86 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"norm. $k E_k$", color=th["fg"])

        # Bottom-left: Upflow / downflow area filling factor vs z
        ax = fig.add_axes([0.96 / 16.0, 0.68 / 9.0, 6.40 / 16.0, 2.78 / 9.0])
        ax.fill_betweenx(z_mm, 0.0, f_up, color=th["teff_c"], alpha=0.22, label="upflow area ($v_z > 0$)")
        ax.fill_betweenx(z_mm, f_up, 100.0, color=th["vrms_c"], alpha=0.20, label="downflow area ($v_z < 0$)")
        ax.plot(f_up, z_mm, color="#FFFFFF", lw=2.0)
        ax.axvline(50.0, color=th["sub_fg"], ls=":", lw=1.0)
        ax.axhline(0.0, color=th["tau_c"], ls="--", lw=1.0, alpha=0.85)
        ax.set_xlim(15.0, 88.0)
        ax.set_xlabel("upflow area fraction [%]"); ax.set_ylabel("height $z$ [Mm]")
        ax.set_title("Convective Upflow / Downflow Area Filling Factor", fontsize=11.3, fontweight="bold", pad=6)
        ax.grid(color=th["grid_c"], lw=0.5, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=9.5, loc="lower right", framealpha=0.88)

        # Bottom-right: Photospheric v_z histogram
        ax = fig.add_axes([8.62 / 16.0, 0.68 / 9.0, 6.45 / 16.0, 2.78 / 9.0])
        fvz = vz_tau1[np.isfinite(vz_tau1)]
        if fvz.size >= 4:
            sd = max(float(np.std(fvz)), 1e-12)
            skew = float(np.mean(((fvz - float(np.mean(fvz))) / sd) ** 3))
            ax.hist(fvz, bins=40, density=True, color=th["vrms_c"], alpha=0.55, edgecolor=th["bg"], lw=0.4,
                    label=rf"$v_z(\tau=1)$: mean {float(np.mean(fvz)):+.2f}, skew {skew:+.2f}")
            ax.legend(fontsize=9.5, loc="upper right", framealpha=0.88)
        ax.axvline(0.0, color="white", ls="--", lw=1.0, alpha=0.7)
        ax.set_xlabel(r"vertical velocity $v_z$ at $\tau_\mathrm{Ross}=1$ [km s$^{-1}$]")
        ax.set_ylabel("probability density")
        ax.set_title("Photospheric Velocity Distribution (granule/lane asymmetry)",
                     fontsize=11.3, fontweight="bold", pad=6)
        ax.grid(color=th["grid_c"], lw=0.5, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

        _title(fig, f"{title}   granulation scales & spectra", t, t_unit_s, t_unit, teff_now, teff_in, subtitle, dark=True)
        fig.savefig(path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_radiative_engine_frame(
    path: str,
    t: float,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    z_mm: np.ndarray,
    rad: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 8: Radiative heating/cooling Q_rad/rho, specific entropy s, surface cooling map & electron density n_e."""
    th = _DARK_THEME
    q_xz = np.asarray(rad["q_xz"], dtype=np.float64)
    q_tau1 = np.asarray(rad["q_tau1"], dtype=np.float64)
    s_xz = np.asarray(rad["s_xz"], dtype=np.float64)
    ne_xz = rad.get("ne_xz")
    z_tau1_xz = np.asarray(rad["z_tau1_xz"], dtype=np.float64)

    # Clean power-of-10 scaling for Q_rad / rho on tau = 1 (no awkward matplotlib 1eN offset text)
    q1_raw = _sym_limit(q_tau1, 98.5, 1.0)
    q1_exp = int(math.floor(math.log10(q1_raw)))
    q1_scale = 10.0 ** q1_exp

    with plt.rc_context(_rc_theme(dark=True, font_size=11.5)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])

        # Top-left: Specific radiative heating/cooling Q_rad/rho (y = 0)
        ax = fig.add_axes([0.92 / 16.0, 4.46 / 9.0, 5.80 / 16.0, 2.94 / 9.0])
        qlim = _sym_limit(q_xz, 99.2, 1.0)
        im = ax.pcolormesh(x_mm, z_mm, q_xz, cmap="RdBu_r",
                           norm=SymLogNorm(linthresh=qlim * 0.02, vmin=-qlim, vmax=qlim),
                           shading="gouraud", rasterized=True)
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color=th["tau_c"], ls="--", lw=1.1, alpha=0.9)
        ax.set_ylabel("height $z$ [Mm]")
        ax.set_title(r"Radiative heating/cooling $Q_\mathrm{rad}/\rho$, $y=0$  (blue = cooling, red = heating)",
                     fontsize=10.6, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([6.82 / 16.0, 4.46 / 9.0, 0.17 / 16.0, 2.94 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"$Q_\mathrm{rad}/\rho$ [erg g$^{-1}$ s$^{-1}$]", color=th["fg"])

        # Top-right: Specific entropy s (y = 0)
        ax = fig.add_axes([8.72 / 16.0, 4.46 / 9.0, 5.85 / 16.0, 2.94 / 9.0])
        s_pl = s_xz / 1.0e9
        fin_s = s_pl[np.isfinite(s_pl)]
        if fin_s.size >= 4:
            s0, s1 = np.percentile(fin_s, [1.5, 99.0])
            if s1 <= s0 + 1e-6:
                s0, s1 = float(np.mean(fin_s)) - 0.1, float(np.mean(fin_s)) + 0.1
        else:
            s0, s1 = 1.5, 2.5
        im = ax.pcolormesh(x_mm, z_mm, s_pl, cmap="viridis", vmin=s0, vmax=s1, shading="gouraud", rasterized=True)
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color=th["tau_c"], ls="--", lw=1.1, alpha=0.9)
        ax.set_title(r"Specific entropy $s(x, z)$, $y=0$  (low-entropy downdraft plumes)",
                     fontsize=10.8, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([14.68 / 16.0, 4.46 / 9.0, 0.17 / 16.0, 2.94 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"$s$ [$10^9$ erg g$^{-1}$ K$^{-1}$]", color=th["fg"])

        # Bottom-left: Radiative cooling map on tau_Ross = 1
        ax = fig.add_axes([0.92 / 16.0, 0.68 / 9.0, 2.90 / 16.0, 2.86 / 9.0])
        q1_pl = q_tau1 / q1_scale
        q1_lim = q1_raw / q1_scale
        im = ax.imshow(q1_pl.T, origin="lower", extent=[float(x_mm[0]), float(x_mm[-1]), float(y_mm[0]), float(y_mm[-1])],
                       cmap="RdBu_r", interpolation="bicubic", vmin=-q1_lim, vmax=q1_lim)
        ax.set_xlabel("$x$ [Mm]"); ax.set_ylabel("$y$ [Mm]")
        ax.set_title(r"$Q_\mathrm{rad}/\rho$ at $\tau_\mathrm{Ross}=1$" + "\n(blue = cooling tops, red = lanes)",
                     fontsize=10.5, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([3.92 / 16.0, 0.68 / 9.0, 0.16 / 16.0, 2.86 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"])
        cb.set_label(rf"[$10^{{{q1_exp}}}$ erg g$^{{-1}}$ s$^{{-1}}$]", color=th["fg"])

        # Bottom-right: Electron number density log10(n_e) (y = 0)
        ax = fig.add_axes([5.82 / 16.0, 0.68 / 9.0, 8.75 / 16.0, 2.86 / 9.0])
        if ne_xz is not None and np.any(np.isfinite(ne_xz)):
            lne = np.log10(np.maximum(np.asarray(ne_xz, dtype=np.float64), 1e-30))
            n0, n1 = np.nanpercentile(lne, [1.0, 99.5])
            if not (math.isfinite(n0) and math.isfinite(n1)) or n1 <= n0 + 0.1:
                n0, n1 = 6.0, 16.0
            im = ax.pcolormesh(x_mm, z_mm, lne, cmap="cividis", vmin=n0, vmax=n1, shading="gouraud", rasterized=True)
            cb = fig.colorbar(im, cax=fig.add_axes([14.68 / 16.0, 0.68 / 9.0, 0.17 / 16.0, 2.86 / 9.0]))
            cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"$\log_{10}\,n_e$ [cm$^{-3}$]", color=th["fg"])
        else:
            ax.text(0.5, 0.5, "n_e unavailable (rebuild EOS table)", transform=ax.transAxes,
                    ha="center", va="center", color=th["sub_fg"])
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color=th["tau_c"], ls="--", lw=1.2, alpha=0.95)
        ax.set_xlim(float(x_mm[0]), float(x_mm[-1]))
        ax.set_ylim(float(z_mm[0]), float(z_mm[-1]))
        ax.set_xlabel("$x$ [Mm]"); ax.set_ylabel("height $z$ [Mm]")
        ax.set_title(r"Electron number density $\log_{10}\,n_e$, $y=0$  (H-ionization front beneath $\tau_\mathrm{Ross}=1$)",
                     fontsize=11.0, fontweight="bold", pad=5)

        _title(fig, f"{title}   radiative engine & ionization", t, t_unit_s, t_unit, teff_now, teff_in, subtitle, dark=True)
        fig.savefig(path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)
