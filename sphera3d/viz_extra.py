"""Additional time-evolving 3D diagnostic movies for SPHERA-3D (box-in-a-star & star-in-a-box):

1. Optical-depth tomography (T and v_z/v_r on four constant log10 tau_Ross surfaces; Mollweide maps for global)
2. 3D cutaway (box or spherical octant cutaway with log T interior, tau_Ross = 1 contour) + 3D tau_Ross = 1 relief
3. Time-height / time-radius (Hovmöller) wave, convective flux/luminosity, and radial-oscillation evolution
4. 2D T - log10(tau_Ross) phase-space column density with upflow/downflow (outflow/inflow) split
5. Center-to-limb darkening & oblique granulation views (box-in-a-star)
6. Shocks, Mach number, intergranular vorticity & turbulent pressure (box-in-a-star)
7. Granulation power spectra, convective scale vs. depth, filling factor & brightness-velocity joint PDF (box-in-a-star)
8. Radiative cooling/heating engine, specific entropy plumes & electron-density ionization front (box-in-a-star)
9. Convective energy transport, buoyancy work & vertical flux budget (box-in-a-star)
10. Synthetic 3D LTE spectral line profiles, C-shape bisector & line-core Dopplergram (box-in-a-star)
11. 3D volumetric subsurface convection plumes, vortex tubes & supersonic shock pockets (box-in-a-star)
12. Acoustic pressure waves, reverse granulation & asteroseismic stability cavities (box-in-a-star)
13. Granule morphology segmentation, equivalent-diameter census & horizontal divergence (box-in-a-star)
14. Multi-wavelength UV (350 nm), CIE 1931 true-color RGB, H-band (1.64 um) & CO band (4.65 um) surface maps + formation heights (box-in-a-star)
15. 3D MLT thermodynamics: adiabatic index Gamma_1, superadiabatic gradient nabla vs nabla_ad & velocity split (box-in-a-star)
16. 3D volumetric temperature isotherm surfaces (8 temperatures, 4 per panel; box-in-a-star)
"""

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LogNorm, PowerNorm, SymLogNorm, TwoSlopeNorm  # noqa: E402
from matplotlib.ticker import MaxNLocator, NullFormatter  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from .mono_opacity import BANDS_NM, N_G  # noqa: E402

from .viz import (  # noqa: E402
    MM,
    _DARK_THEME,
    _bicubic_map,
    _canvas,
    _log_T_ticks,
    _rc_theme,
    _save_png,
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


def extra_axis_limits(Hp_cm: float, t_u_s: float, logg: float, conv_ratio: float = 1.0) -> Dict[str, object]:
    """Fixed per-run x/y-axis limits for time-evolving extra-movie panels so axes stay constant across every frame
    while automatically adapting to dwarfs vs. giants. conv_ratio: speed of the convection relative to the sound speed,
    Sun = 1 (scaling.convection_speed_ratio): cool dwarfs have ~0.2, and with the Sun's limits their velocities,
    Mach numbers and contrasts (~ conv_ratio^2) were invisible (until 2026-12-25)."""
    c_T_kms = max(float(Hp_cm) / max(float(t_u_s), 1e-30) / 1.0e5, 1.0)
    giant = min(max((4.4 - float(logg)) / 2.8, 0.0), 1.0)
    vz_lim = max(2.0 * math.ceil(((1.8 + 1.3 * giant) * c_T_kms) / 2.0), 6.0)
    ma_lim = 0.5 * math.ceil((3.0 + 2.0 * giant) / 0.5)
    pt_lim = 10.0 * math.ceil((50.0 + 50.0 * giant) / 10.0)
    spec_v_lim = max(12.0, vz_lim)
    bis_lo = round(-(1.5 + 1.0 * giant), 1)
    bis_hi = round(1.0 + 0.5 * giant, 1)
    flux_lo = round(-(0.6 + 0.2 * giant), 2)
    flux_hi = round(1.8 + 0.2 * giant, 2)
    # Characteristic acoustic cutoff frequency nu_ac ~ sqrt(5/3) / (4 pi t_u) [Hz]
    nu_ref_hz = 0.103 / max(float(t_u_s), 1e-6)
    if nu_ref_hz >= 5.0e-4:
        nu_unit, nu_scale = "mHz", 1.0e3
    else:
        nu_unit, nu_scale = r"\mu\mathrm{Hz}", 1.0e6
    nu_lim = max(2.0 * math.ceil((2.2 * nu_ref_hz * nu_scale) / 2.0), 4.0)
    gran_d_lim = float(20.0 * float(Hp_cm) / MM)
    mwl_c_lim = float(45.0 + 10.0 * giant)
    cs_lim = float(2.0 * math.ceil(max(18.0, 3.0 * c_T_kms) / 2.0))
    i_lim = 0.45 + 0.20 * giant
    fc = 1.0
    q = float(conv_ratio)
    if q < 0.7:
        def nice(x):                                         # next larger 1, 1.5, 2, 3, 4, 5, 6, 8 x 10^n
            p = 10.0 ** math.floor(math.log10(x))
            return float(next(m for m in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0) if m * p >= x * 0.999) * p)
        fc = max(q * q, 0.01)
        vz_lim, ma_lim, pt_lim = nice(0.8 * q * vz_lim), nice(q * ma_lim), nice(1.5 * fc * pt_lim)
        cs_lim = nice(3.0 * c_T_kms)
        bis_lo, bis_hi = -nice(q * abs(bis_lo)), nice(q * bis_hi)
        i_lim, mwl_c_lim = nice(1.5 * fc * i_lim), nice(3.0 * fc * mwl_c_lim)
        fc = i_lim / 0.45
    # tau_Ross = 1 relief around its mean height: up to ~1.9 H_p in giants (start-up peaks), ~ contrast in slow dwarfs;
    # bolometric contrast at any mu: up to ~20%
    relief_lim_km = 2.0 * min(1.0, 2.0 * fc) * float(Hp_cm) / 1.0e5
    clv_c_lim = 25.0 if q >= 0.7 else nice(30.0 * fc)
    pwr_i_lo = float(round(1.0 - i_lim, 4))
    pwr_i_hi = float(round(1.0 + i_lim, 4))
    return {
        "vz_lim": float(vz_lim),
        "ma_lim": float(ma_lim),
        "pt_lim": float(pt_lim),
        "spec_v_lim": float(spec_v_lim),
        "bis_lo": float(bis_lo),
        "bis_hi": float(bis_hi),
        "flux_lo": float(flux_lo),
        "flux_hi": float(flux_hi),
        "nu_unit": nu_unit,
        "nu_scale": float(nu_scale),
        "nu_lim": float(nu_lim),
        "Hp_cm": float(Hp_cm),
        "gran_d_lim": gran_d_lim,
        "mwl_c_lim": mwl_c_lim,
        "cs_lim": cs_lim,
        "pwr_i_lo": pwr_i_lo,
        "pwr_i_hi": pwr_i_hi,
        "slow": q < 0.7,
        "contrast_f": min(fc, 1.0),
        "relief_lim_km": float(relief_lim_km),
        "clv_c_lim": float(clv_c_lim),
    }


MWL_LAMS_NM: Tuple[float, ...] = tuple(b[0] for b in BANDS_NM)      # nominal wavelengths (mono_opacity.py)
_CIE_VIS_SLICE = slice(1, 8)                                       # the 7 visible bands, 380..650 nm


def _cie_cmf(lam_nm) -> np.ndarray:
    """CIE 1931 2-deg colour matching functions (3, n): the multi-lobe fit of Wyman, Sloan & Shirley (2013)."""
    lam = np.asarray(lam_nm, dtype=np.float64)

    def g(mu, s1, s2):
        return np.exp(-0.5 * ((lam - mu) / np.where(lam < mu, s1, s2)) ** 2)

    return np.array([1.056 * g(599.8, 37.9, 31.0) + 0.362 * g(442.0, 16.0, 26.7) - 0.065 * g(501.1, 20.4, 26.2),
                     0.821 * g(568.8, 46.9, 40.5) + 0.286 * g(530.9, 16.3, 31.1),
                     1.217 * g(437.0, 11.8, 36.0) + 0.681 * g(459.0, 26.0, 13.8)])


def _cie_band_weights() -> np.ndarray:
    """(7, 3) integrals of the colour matching functions over the visible bands [nm]; the first and the last band
    also take the faint ends of the visible range (360-365 and 675-780 nm)."""
    edges = [360.0] + [b[2] for b in BANDS_NM[1:7]] + [780.0]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        lam = np.arange(lo, hi, 0.5) + 0.25
        out.append(0.5 * _cie_cmf(lam).sum(axis=1))
    return np.array(out)


_CIE_W7 = _cie_band_weights()
_XYZ_TO_SRGB = np.array([
    [ 3.2406, -1.5372, -0.4986],
    [-0.9689,  1.8758,  0.0415],
    [ 0.0557, -0.2040,  1.0570],
], dtype=np.float64)


def _mono_intensities_dev(xp, T, chi0, H_top, dz: np.ndarray, lams_nm: Sequence[float], nsub: int = 4):
    """Vertical emergent intensities (nlam, nx, ny) of B_lambda at lams_nm, all with the extinction chi0 [cm^-1]
    (nz, nx, ny), and horizontal-mean contribution functions (nlam, nz), with adaptive vertical sub-stepping (up to nsub steps where |d ln chi| or |d ln T| is large).
    Dispatches to GPU CUDA, Numba CPU, or vectorized NumPy fallback."""
    from .backend import to_numpy
    from .gpu_ops import is_cupy

    H_P, C_L, K_B = 6.62607015e-27, 2.99792458e10, 1.380649e-16
    lams = np.asarray(lams_nm, dtype=np.float64)
    lam_cm = lams * 1.0e-7
    hnu_k = (H_P * C_L / lam_cm) / K_B
    b_pref = 2.0 * H_P * C_L * C_L / (lam_cm ** 5)
    op_fac = np.ones(len(lams), dtype=np.float64)
    dz_a = np.ascontiguousarray(dz, dtype=np.float64)
    ns = max(int(nsub), 1)

    if is_cupy(xp):
        from .gpu_rt import mono_intensities as gpu_mono
        return gpu_mono(T, chi0, H_top, dz_a, hnu_k, b_pref, op_fac, nsub=ns)

    T_h = np.ascontiguousarray(to_numpy(T), dtype=np.float64)
    c0_h = np.ascontiguousarray(to_numpy(chi0), dtype=np.float64)
    Ht_h = np.ascontiguousarray(to_numpy(H_top), dtype=np.float64)

    from .cpu_numba import available as numba_ok, mono_intensities as cpu_mono
    if numba_ok():
        return cpu_mono(T_h, c0_h, Ht_h, dz_a, hnu_k, b_pref, op_fac, nsub=ns)

    # Vectorized NumPy fallback with nsub vertical sub-steps in (ln T, ln chi)
    nz_s, nx_, ny_ = T_h.shape
    nlam = len(lams)
    I_out = np.empty((nlam, nx_, ny_), dtype=np.float64)
    cf_mean = np.zeros((nlam, nz_s), dtype=np.float64)
    lnT = np.log(np.maximum(T_h, 500.0))
    lnc0 = np.log(np.maximum(c0_h, 1e-300))
    dt_cell = np.empty((nz_s - 1, nx_, ny_), dtype=np.float64)
    for il in range(nlam):
        hnk = float(hnu_k[il])
        bp = float(b_pref[il])
        of = float(op_fac[il])
        ln_of = math.log(max(of, 1e-300))
        q = np.zeros((nx_, ny_), dtype=np.float64)
        for k in range(nz_s - 1):
            lT0, lT1 = lnT[k], lnT[k + 1]
            lc0, lc1 = lnc0[k] + ln_of, lnc0[k + 1] + ln_of
            hsub = float(dz_a[k]) / float(ns)
            B_prev = bp / np.expm1(np.clip(hnk * np.exp(-lT0), 1e-4, 200.0))
            c_prev = np.exp(lc0)
            dt_tot = np.zeros((nx_, ny_), dtype=np.float64)
            for s in range(1, ns + 1):
                f = float(s) / float(ns)
                T_s = np.exp(lT0 + f * (lT1 - lT0))
                c_s = np.exp(lc0 + f * (lc1 - lc0))
                B_s = bp / np.expm1(np.clip(hnk / T_s, 1e-4, 200.0))
                lr = (lc1 - lc0) / float(ns)
                sm = np.abs(lr) < 1e-4
                c_lm = np.where(sm, 0.5 * (c_prev + c_s) * (1.0 - lr * lr / 12.0),
                                (c_s - c_prev) / np.where(sm, 1.0, lr))
                dt_s = c_lm * hsub
                dt_tot += dt_s
                ex = np.exp(-dt_s)
                phi = np.where(dt_s > 1e-6, -np.expm1(-dt_s) / np.maximum(dt_s, 1e-300), 1.0 - 0.5 * dt_s)
                q = q * ex - (B_s - B_prev) * phi
                B_prev, c_prev = B_s, c_s
            dt_cell[k] = dt_tot
        c_top = np.maximum(c0_h[-1] * of, 1e-300)
        tt = c_top * Ht_h
        B_top = bp / np.expm1(np.clip(hnk / np.maximum(T_h[-1], 500.0), 1e-4, 200.0))
        I_out[il] = np.maximum(q * np.exp(-tt) + B_top, 0.0)
        tau = np.empty((nz_s, nx_, ny_), dtype=np.float64)
        tau[-1] = tt
        tau[:-1] = tt[None] + np.cumsum(dt_cell[::-1], axis=0)[::-1]
        B_all = bp / np.expm1(np.clip(hnk / np.maximum(T_h, 500.0), 1e-4, 200.0))
        cf_mean[il] = np.mean(B_all * (c0_h * of) * np.exp(-np.minimum(tau, 80.0)), axis=(1, 2))
    return I_out, cf_mean


def _band_intensities(xp, mono, T, P, rho, H_top, dz: np.ndarray, nsub: int = 4):
    """Vertical intensities (n_band, nx, ny) and mean contribution functions (n_band, nz) of the bands of
    mono_opacity.BANDS_NM: the mean over the N_G opacity groups of each band."""
    I_b = cf_b = None
    for i, lam in enumerate(MWL_LAMS_NM):
        for ig in range(N_G):
            chi = mono.kappa(xp, i, ig, T, P) * rho
            I1, cf1 = _mono_intensities_dev(xp, T, chi, H_top, dz, (lam,), nsub=nsub)
            if I_b is None:
                I_b = np.zeros((len(MWL_LAMS_NM),) + I1.shape[1:])
                cf_b = np.zeros((len(MWL_LAMS_NM), cf1.shape[1]))
            I_b[i] += I1[0] / N_G
            cf_b[i] += cf1[0] / N_G
    return I_b, cf_b


def _cie_srgb_from_spectrum(I_vis: np.ndarray) -> np.ndarray:
    """sRGB image (nx, ny, 3) of the 7 visible band intensities (7, nx, ny): CIE 1931 XYZ, the standard matrix (white
    = D65) and the standard sRGB transfer curve. Every pixel has the hue and saturation of the star there. Brightness:
    the average surface is shown close to full brightness; what is brighter approaches the maximum smoothly, so the
    granules keep their structure, with less contrast than the intensity has. (Until 2026-12-23 it was scaled to the
    brightest granules: the average surface then had half their light, and dim orange looks brown.)"""
    XYZ = np.tensordot(I_vis, _CIE_W7, axes=([0], [0]))              # (nx, ny, 3)
    rgb_lin = np.maximum(np.tensordot(XYZ, _XYZ_TO_SRGB.T, axes=([-1], [0])), 0.0)
    m = np.maximum(np.max(rgb_lin, axis=-1, keepdims=True), 1e-300)
    x = 1.2 * m / max(float(np.max(np.mean(rgb_lin, axis=(0, 1)))), 1e-300)         # brightness / average surface
    u = np.clip(rgb_lin / m * x / (1.0 + x ** 4) ** 0.25, 0.0, 1.0)                 # f(average) = 0.90, f < 1
    srgb = np.where(u <= 0.0031308, 12.92 * u, 1.055 * np.maximum(u, 1e-12) ** (1.0 / 2.4) - 0.055)
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def _synth_diagnostic_lines_dev(xp, B, cc, eb, vw, vz, dz: np.ndarray, v_grid: np.ndarray,
                                s_weak: float = 3.5, s_strong: float = 35.0):
    """Synthesize weak + strong LTE vertical diagnostic lines and continuum on GPU, Numba CPU, or NumPy."""
    from .backend import to_numpy
    from .gpu_ops import is_cupy

    if is_cupy(xp):
        from .gpu_rt import synth_diagnostic_lines as gpu_synth
        return gpu_synth(B, cc, eb, vw, vz, dz, v_grid, s_weak=s_weak, s_strong=s_strong)

    B_h = np.ascontiguousarray(to_numpy(B), dtype=np.float64)
    cc_h = np.ascontiguousarray(to_numpy(cc), dtype=np.float64)
    eb_h = np.ascontiguousarray(to_numpy(eb), dtype=np.float64)
    vw_h = np.ascontiguousarray(to_numpy(vw), dtype=np.float64)
    vz_h = np.ascontiguousarray(to_numpy(vz), dtype=np.float64)
    dz_h = np.ascontiguousarray(dz, dtype=np.float64)
    vg_h = np.ascontiguousarray(v_grid, dtype=np.float64)

    from .cpu_numba import available as numba_ok, synth_diagnostic_lines as cpu_synth
    if numba_ok():
        return cpu_synth(B_h, cc_h, eb_h, vw_h, vz_h, dz_h, vg_h, s_weak=s_weak, s_strong=s_strong)

    # Pure-NumPy fallback
    nz_s, nx_, ny_ = B_h.shape
    nv = len(vg_h)
    dz3 = dz_h[:, None, None]
    dB_arr = np.diff(B_h, axis=0)
    dt_c = 0.5 * (cc_h[:-1] + cc_h[1:]) * dz3
    ec = np.exp(-dt_c)
    phic = np.where(dt_c > 1e-6, -np.expm1(-dt_c) / np.maximum(dt_c, 1e-300), 1.0 - 0.5 * dt_c)
    qc = np.zeros((nx_, ny_), dtype=np.float64)
    for k in range(1, nz_s):
        qc = qc * ec[k - 1] - dB_arr[k - 1] * phic[k - 1]
    I_c = np.maximum(qc + B_h[-1], 0.0)

    I_weak = np.empty((nv, nx_, ny_), dtype=np.float64)
    I_strong = np.empty((nv, nx_, ny_), dtype=np.float64)
    for iv, vv in enumerate(vg_h):
        u = (float(vv) + vz_h) / vw_h
        prof = np.exp(-np.minimum(u * u, 40.0))
        cw = cc_h + s_weak * eb_h * prof
        cs = cc_h + s_strong * eb_h * prof
        dtw = 0.5 * (cw[:-1] + cw[1:]) * dz3
        dts = 0.5 * (cs[:-1] + cs[1:]) * dz3
        ew = np.exp(-dtw)
        es = np.exp(-dts)
        phiw = np.where(dtw > 1e-6, -np.expm1(-dtw) / np.maximum(dtw, 1e-300), 1.0 - 0.5 * dtw)
        phis = np.where(dts > 1e-6, -np.expm1(-dts) / np.maximum(dts, 1e-300), 1.0 - 0.5 * dts)
        qw = np.zeros((nx_, ny_), dtype=np.float64)
        qs = np.zeros((nx_, ny_), dtype=np.float64)
        for k in range(1, nz_s):
            qw = qw * ew[k - 1] - dB_arr[k - 1] * phiw[k - 1]
            qs = qs * es[k - 1] - dB_arr[k - 1] * phis[k - 1]
        I_weak[iv] = np.maximum(qw + B_h[-1], 0.0)
        I_strong[iv] = np.maximum(qs + B_h[-1], 0.0)
    return I_weak, I_strong, I_c


def _compute_bisector(v_arr: np.ndarray, prof_norm: np.ndarray, n_pts: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    """Compute spectral line bisector (v_bis, flux_levels) from core + 0.03 up to 0.94."""
    i_min = int(np.argmin(prof_norm))
    f_min = float(prof_norm[i_min])
    f_hi = min(0.95, float(min(prof_norm[0], prof_norm[-1])) - 0.02)
    if f_hi <= f_min + 0.05 or i_min <= 0 or i_min >= len(v_arr) - 1:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    levels = np.linspace(f_min + 0.03, f_hi, n_pts)
    v_l, f_l = v_arr[:i_min + 1][::-1], prof_norm[:i_min + 1][::-1]
    v_r, f_r = v_arr[i_min:], prof_norm[i_min:]
    return 0.5 * (np.interp(levels, f_l, v_l) + np.interp(levels, f_r, v_r)), levels


def _raycast_volume_fast(vol_a: np.ndarray, vol_b: np.ndarray, mode: str, z0_frac: float,
                         W: int = 480, H: int = 400, n_steps: int = 128,
                         elev_deg: float = 24.0, azim_deg: float = -52.0):
    """Fast front-to-back 3D volume ray-caster (uses compiled Numba @njit with trilinear sampling and early ray
    termination when available; falls back to an optimized active-ray float32 NumPy loop)."""
    el, az = math.radians(elev_deg), math.radians(azim_deg)
    cam_pos = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
    fwd = -cam_pos
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)

    aspect = np.array([1.0, 1.0, 0.72], dtype=np.float64)
    half = 0.5 * aspect
    u_lin = np.linspace(-0.88, 0.88, W)
    v_lin = np.linspace(-0.74, 0.74, H)
    bg = (14.0 / 255.0, 17.0 / 255.0, 23.0 / 255.0)
    mode_int = 0 if mode == "plumes" else 1

    from .cpu_numba import available as numba_ok, raycast_volume as nb_raycast
    if numba_ok():
        rgb = nb_raycast(vol_a, vol_b, mode_int, float(z0_frac), W, H, n_steps, right, up, fwd, aspect,
                         float(u_lin[0]), float(u_lin[1] - u_lin[0]), float(v_lin[0]), float(v_lin[1] - v_lin[0]), bg)
    else:
        UU, VV = np.meshgrid(u_lin, v_lin)
        ro = UU[..., None] * right + VV[..., None] * up - 1.5 * fwd
        inv_d = np.where(np.abs(fwd) > 1e-12, 1.0 / np.where(np.abs(fwd) > 1e-12, fwd, 1.0), 1e12)
        t1, t2 = (-half - ro) * inv_d, (half - ro) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=-1)
        tmax = np.min(np.maximum(t1, t2), axis=-1)
        hit_y, hit_x = np.where(tmax > tmin)
        ro_h = ro[hit_y, hit_x].astype(np.float32)
        t0_h = tmin[hit_y, hit_x].astype(np.float32)
        dt_h = ((tmax[hit_y, hit_x] - tmin[hit_y, hit_x]) / n_steps).astype(np.float32)
        fwd_f = fwd.astype(np.float32)
        half_f = half.astype(np.float32)
        inv_a = (1.0 / aspect).astype(np.float32)
        nz_u, nx_u, ny_u = vol_a.shape
        r_h = np.zeros(len(hit_y), dtype=np.float32)
        g_h = np.zeros(len(hit_y), dtype=np.float32)
        b_h = np.zeros(len(hit_y), dtype=np.float32)
        tr_h = np.ones(len(hit_y), dtype=np.float32)
        act = np.arange(len(hit_y), dtype=np.int64)
        for s in range(n_steps):
            if act.size == 0:
                break
            ts = t0_h[act] + (s + 0.5) * dt_h[act]
            fx = (ro_h[act, 0] + ts * fwd_f[0] + half_f[0]) * inv_a[0]
            fy = (ro_h[act, 1] + ts * fwd_f[1] + half_f[1]) * inv_a[1]
            fz = (ro_h[act, 2] + ts * fwd_f[2] + half_f[2]) * inv_a[2]
            ix = np.clip((fx * (nx_u - 1) + 0.5).astype(np.int32), 0, nx_u - 1)
            iy = np.clip((fy * (ny_u - 1) + 0.5).astype(np.int32), 0, ny_u - 1)
            iz = np.clip((fz * (nz_u - 1) + 0.5).astype(np.int32), 0, nz_u - 1)
            va, vb = vol_a[iz, ix, iy], vol_b[iz, ix, iy]
            if mode_int == 0:
                cold = np.clip((-va - 0.85) / 2.2, 0.0, 1.0) * np.clip((-vb - 0.3) / 4.0, 0.0, 1.0)
                hot = (np.clip((va - 0.65) / 1.8, 0.0, 1.0) * np.clip((vb - 0.5) / 4.5, 0.0, 1.0)
                       * (fz < z0_frac + 0.05))
                surf = np.exp(-((fz - z0_frac) / 0.012) ** 2) * 0.08
                a_c, a_h = (cold ** 1.35) * 0.24, (hot ** 1.5) * 0.09
                alpha = np.clip(a_c + a_h + surf, 0.0, 0.95)
                inv_den = 1.0 / np.maximum(a_c + a_h + surf, 1e-6)
                cr = (a_c * (0.10 + 0.35 * cold) + a_h * 1.00 + surf * 0.90) * inv_den
                cg = (a_c * (0.68 + 0.30 * cold) + a_h * 0.52 + surf * 0.75) * inv_den
                cb = (a_c * 1.00 + a_h * 0.14 + surf * 0.50) * inv_den
            else:
                vort = np.clip((va - 1.6) / 3.2, 0.0, 1.0)
                shk = np.clip((vb - 1.10) / 1.4, 0.0, 1.0)
                a_v, a_s = (vort ** 1.45) * 0.19, (shk ** 1.35) * 0.28
                alpha = np.clip(a_v + a_s, 0.0, 0.95)
                inv_den = 1.0 / np.maximum(a_v + a_s, 1e-6)
                cr = (a_v * (0.65 + 0.35 * vort) + a_s * 1.00) * inv_den
                cg = (a_v * (0.25 + 0.55 * vort) + a_s * (0.22 + 0.55 * shk)) * inv_den
                cb = (a_v * (0.98 - 0.30 * vort) + a_s * 0.18) * inv_den
            w = tr_h[act] * alpha
            r_h[act] += w * cr
            g_h[act] += w * cg
            b_h[act] += w * cb
            tr_h[act] *= (1.0 - alpha)
            if (s & 7) == 7:
                act = act[tr_h[act] > 0.015]
        rgb = np.empty((H, W, 3), dtype=np.float32)
        rgb[..., 0], rgb[..., 1], rgb[..., 2] = bg[0], bg[1], bg[2]
        rgb[hit_y, hit_x, 0] = np.clip(r_h + tr_h * bg[0], 0.0, 1.0)
        rgb[hit_y, hit_x, 1] = np.clip(g_h + tr_h * bg[1], 0.0, 1.0)
        rgb[hit_y, hit_x, 2] = np.clip(b_h + tr_h * bg[2], 0.0, 1.0)

    def proj(pts3):
        pts3 = np.asarray(pts3, dtype=np.float64)
        px = (pts3 @ right - u_lin[0]) / (u_lin[-1] - u_lin[0]) * (W - 1)
        py = (pts3 @ up - v_lin[0]) / (v_lin[-1] - v_lin[0]) * (H - 1)
        return px, py

    return rgb, proj, half


def _round_iso_temp(val: float) -> float:
    return round(val / 100.0) * 100.0 if val < 10000.0 else round(val / 500.0) * 500.0


def isotherm_levels_from_T(T_arr: np.ndarray, n: int = 8) -> np.ndarray:
    """Fixed per-run log-spaced isotherm temperatures (default 8, 4 per panel) spanning the full T range."""
    Ta = np.asarray(T_arr, dtype=np.float64)
    Ta = np.where(np.isfinite(Ta) & (Ta > 0.0), Ta, np.nan)
    if Ta.ndim == 3:
        lm = np.nanmean(Ta, axis=(1, 2))
        T_lo = max(float(np.nanpercentile(Ta, 2.0)), float(np.nanmin(lm)) * 1.03)
        T_hi = min(float(np.nanpercentile(Ta, 98.0)), float(np.nanmax(lm)) * 0.96)
    else:
        T_lo = float(np.nanmin(Ta)) * 1.03
        T_hi = float(np.nanmax(Ta)) * 0.96
    if not (math.isfinite(T_lo) and math.isfinite(T_hi)) or T_hi <= T_lo * 1.15:
        T_lo = max(float(np.nanmin(Ta)), 500.0)
        T_hi = max(float(np.nanmax(Ta)), T_lo * 1.5)
    raw = np.geomspace(T_lo, T_hi, int(n))
    lvls = np.array([_round_iso_temp(float(v)) for v in raw], dtype=np.float64)
    # Guarantee strictly increasing levels for very narrow temperature ranges
    for i in range(1, len(lvls)):
        if lvls[i] <= lvls[i - 1]:
            lvls[i] = lvls[i - 1] + (100.0 if lvls[i - 1] < 10000.0 else 500.0)
    return lvls


def _hex_to_rgb_f32(h: str) -> np.ndarray:
    s = h.lstrip("#")
    return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float32) / 255.0


def _raycast_isotherms_fast(vol_lnT: np.ndarray, iso_vals: np.ndarray, colors_rgb: np.ndarray, alphas: np.ndarray,
                            W: int = 480, H: int = 400, n_steps: int = 128,
                            elev_deg: float = 24.0, azim_deg: float = -52.0):
    """Front-to-back ray-caster for 4 shaded translucent 3D isosurfaces (Numba @njit with vectorized NumPy fallback)."""
    el, az = math.radians(elev_deg), math.radians(azim_deg)
    cam_pos = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
    fwd = -cam_pos
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)

    aspect = np.array([1.0, 1.0, 0.72], dtype=np.float64)
    half_b = 0.5 * aspect
    u_lin = np.linspace(-0.88, 0.88, W)
    v_lin = np.linspace(-0.74, 0.74, H)
    bg = (14.0 / 255.0, 17.0 / 255.0, 23.0 / 255.0)
    iso_f = np.asarray(iso_vals, dtype=np.float32)
    col_f = np.asarray(colors_rgb, dtype=np.float32)
    al_f = np.asarray(alphas, dtype=np.float32)

    from .cpu_numba import available as numba_ok, raycast_isotherms as nb_iso
    if numba_ok():
        rgb = nb_iso(vol_lnT, iso_f, col_f, al_f, W, H, n_steps, right, up, fwd, aspect,
                     float(u_lin[0]), float(u_lin[1] - u_lin[0]), float(v_lin[0]), float(v_lin[1] - v_lin[0]), bg)
    else:
        light = (-0.55 * right + 0.68 * up - 0.48 * fwd).astype(np.float64)
        light /= np.linalg.norm(light)
        half_v = light - fwd
        half_v /= np.linalg.norm(half_v)
        gz_raw = np.gradient(vol_lnT, axis=0) * (vol_lnT.shape[0] - 1) / float(aspect[2])
        gx_raw = np.gradient(vol_lnT, axis=1) * (vol_lnT.shape[1] - 1) / float(aspect[0])
        gy_raw = np.gradient(vol_lnT, axis=2) * (vol_lnT.shape[2] - 1) / float(aspect[1])
        nz_u, nx_u, ny_u = vol_lnT.shape

        def _samp(arr3, fx, fy, fz):
            px = np.clip(fx * (nx_u - 1), 0.0, nx_u - 1.0001)
            py = np.clip(fy * (ny_u - 1), 0.0, ny_u - 1.0001)
            pz = np.clip(fz * (nz_u - 1), 0.0, nz_u - 1.0001)
            ix0, iy0, iz0 = px.astype(np.int32), py.astype(np.int32), pz.astype(np.int32)
            dx_, dy_, dz_ = px - ix0, py - iy0, pz - iz0
            ox_, oy_, oz_ = 1.0 - dx_, 1.0 - dy_, 1.0 - dz_
            ix1, iy1, iz1 = ix0 + 1, iy0 + 1, iz0 + 1
            return (
                oz_ * (ox_ * (oy_ * arr3[iz0, ix0, iy0] + dy_ * arr3[iz0, ix0, iy1])
                       + dx_ * (oy_ * arr3[iz0, ix1, iy0] + dy_ * arr3[iz0, ix1, iy1]))
                + dz_ * (ox_ * (oy_ * arr3[iz1, ix0, iy0] + dy_ * arr3[iz1, ix0, iy1])
                         + dx_ * (oy_ * arr3[iz1, ix1, iy0] + dy_ * arr3[iz1, ix1, iy1]))
            )

        UU, VV = np.meshgrid(u_lin, v_lin)
        ro = UU[..., None] * right + VV[..., None] * up - 1.5 * fwd
        inv_d = np.where(np.abs(fwd) > 1e-12, 1.0 / np.where(np.abs(fwd) > 1e-12, fwd, 1.0), 1e12)
        t1, t2 = (-half_b - ro) * inv_d, (half_b - ro) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=-1)
        tmax = np.min(np.maximum(t1, t2), axis=-1)
        hit_y, hit_x = np.where(tmax > tmin)
        ro_h = ro[hit_y, hit_x].astype(np.float32)
        t0_h = tmin[hit_y, hit_x].astype(np.float32)
        dt_h = ((tmax[hit_y, hit_x] - tmin[hit_y, hit_x]) / n_steps).astype(np.float32)
        fwd_f, half_f, inv_a = fwd.astype(np.float32), half_b.astype(np.float32), (1.0 / aspect).astype(np.float32)
        light_f, half_vf = light.astype(np.float32), half_v.astype(np.float32)
        n_hit = len(hit_y)
        r_h = np.zeros(n_hit, dtype=np.float32)
        g_h = np.zeros(n_hit, dtype=np.float32)
        b_h = np.zeros(n_hit, dtype=np.float32)
        tr_h = np.ones(n_hit, dtype=np.float32)
        act = np.arange(n_hit, dtype=np.int64)
        fx_prev = (ro_h[:, 0] + t0_h * fwd_f[0] + half_f[0]) * inv_a[0]
        fy_prev = (ro_h[:, 1] + t0_h * fwd_f[1] + half_f[1]) * inv_a[1]
        fz_prev = (ro_h[:, 2] + t0_h * fwd_f[2] + half_f[2]) * inv_a[2]
        v_prev = _samp(vol_lnT, fx_prev, fy_prev, fz_prev)
        n_iso = len(iso_f)
        for s in range(1, n_steps + 1):
            if act.size == 0:
                break
            ts_cur = t0_h[act] + s * dt_h[act]
            fx_cur = (ro_h[act, 0] + ts_cur * fwd_f[0] + half_f[0]) * inv_a[0]
            fy_cur = (ro_h[act, 1] + ts_cur * fwd_f[1] + half_f[1]) * inv_a[1]
            fz_cur = (ro_h[act, 2] + ts_cur * fwd_f[2] + half_f[2]) * inv_a[2]
            v_cur = _samp(vol_lnT, fx_cur, fy_cur, fz_cur)
            dv = v_cur - v_prev
            ev_r, ev_k, ev_t = [], [], []
            for k in range(n_iso):
                d0, d1 = v_prev - iso_f[k], v_cur - iso_f[k]
                mk = np.where(((d0 <= 0.0) & (d1 > 0.0)) | ((d0 > 0.0) & (d1 <= 0.0)))[0]
                if mk.size:
                    dvk = dv[mk]
                    tf = np.clip((iso_f[k] - v_prev[mk]) / np.where(np.abs(dvk) > 1e-12, dvk, 1e-12), 0.0, 1.0)
                    ev_r.append(mk)
                    ev_k.append(np.full(mk.size, k, dtype=np.int32))
                    ev_t.append(tf)
            if ev_r:
                ev_r, ev_k, ev_t = np.concatenate(ev_r), np.concatenate(ev_k), np.concatenate(ev_t)
                if ev_t.size > 1:
                    order = np.lexsort((ev_t, ev_r))
                    ev_r, ev_k, ev_t = ev_r[order], ev_k[order], ev_t[order]
                fx_h = fx_prev[ev_r] + ev_t * (fx_cur[ev_r] - fx_prev[ev_r])
                fy_h = fy_prev[ev_r] + ev_t * (fy_cur[ev_r] - fy_prev[ev_r])
                fz_h = fz_prev[ev_r] + ev_t * (fz_cur[ev_r] - fz_prev[ev_r])
                nx_h, ny_h, nz_h = _samp(gx_raw, fx_h, fy_h, fz_h), _samp(gy_raw, fx_h, fy_h, fz_h), _samp(gz_raw, fx_h, fy_h, fz_h)
                nlen = np.maximum(np.sqrt(nx_h * nx_h + ny_h * ny_h + nz_h * nz_h), 1e-12)
                nx_h, ny_h, nz_h = nx_h / nlen, ny_h / nlen, nz_h / nlen
                ndotl = np.abs(nx_h * light_f[0] + ny_h * light_f[1] + nz_h * light_f[2])
                ndoth = np.abs(nx_h * half_vf[0] + ny_h * half_vf[1] + nz_h * half_vf[2])
                ndotv = np.abs(nx_h * fwd_f[0] + ny_h * fwd_f[1] + nz_h * fwd_f[2])
                shade = np.clip(0.36 + 0.52 * ndotl + 0.24 * (ndoth ** 14), 0.18, 1.18)
                al_h = np.clip(al_f[ev_k] * (0.55 + 0.45 * (1.0 - ndotv)), 0.0, 0.95)
                col_h = col_f[ev_k]
                if ev_r.size == np.unique(ev_r).size:
                    gidx = act[ev_r]
                    w = tr_h[gidx] * al_h
                    r_h[gidx] += w * shade * col_h[:, 0]
                    g_h[gidx] += w * shade * col_h[:, 1]
                    b_h[gidx] += w * shade * col_h[:, 2]
                    tr_h[gidx] *= (1.0 - al_h)
                else:
                    for p in range(ev_r.size):
                        gi = act[ev_r[p]]
                        wp = tr_h[gi] * al_h[p]
                        r_h[gi] += wp * shade[p] * col_h[p, 0]
                        g_h[gi] += wp * shade[p] * col_h[p, 1]
                        b_h[gi] += wp * shade[p] * col_h[p, 2]
                        tr_h[gi] *= (1.0 - al_h[p])
            if (s & 7) == 7:
                keep = tr_h[act] > 0.02
                act = act[keep]
                fx_prev, fy_prev, fz_prev, v_prev = fx_cur[keep], fy_cur[keep], fz_cur[keep], v_cur[keep]
            else:
                fx_prev, fy_prev, fz_prev, v_prev = fx_cur, fy_cur, fz_cur, v_cur
        rgb = np.empty((H, W, 3), dtype=np.float32)
        rgb[..., 0], rgb[..., 1], rgb[..., 2] = bg[0], bg[1], bg[2]
        rgb[hit_y, hit_x, 0] = np.clip(r_h + tr_h * bg[0], 0.0, 1.0)
        rgb[hit_y, hit_x, 1] = np.clip(g_h + tr_h * bg[1], 0.0, 1.0)
        rgb[hit_y, hit_x, 2] = np.clip(b_h + tr_h * bg[2], 0.0, 1.0)

    def proj(pts3):
        pts3 = np.asarray(pts3, dtype=np.float64)
        px = (pts3 @ right - u_lin[0]) / (u_lin[-1] - u_lin[0]) * (W - 1)
        py = (pts3 @ up - v_lin[0]) / (v_lin[-1] - v_lin[0]) * (H - 1)
        return px, py

    return rgb, proj, half_b


def _draw_raycast_3d_axes(ax, proj_fn, half_b, x_mm: np.ndarray, y_mm: np.ndarray, z_mm: np.ndarray, th: dict):
    """Draw wireframe box edges and cube*png-style numeric ticks & $x$ / $y$ / $z$ [Mm] labels on a ray-cast 3D panel."""
    hx, hy, hz_b = half_b
    box_edges = [
        ([-hx, hx], [-hy, -hy], [-hz_b, -hz_b]), ([-hx, hx], [hy, hy], [-hz_b, -hz_b]),
        ([-hx, -hx], [-hy, hy], [-hz_b, -hz_b]), ([hx, hx], [-hy, hy], [-hz_b, -hz_b]),
        ([-hx, hx], [-hy, -hy], [hz_b, hz_b]), ([-hx, hx], [hy, hy], [hz_b, hz_b]),
        ([-hx, -hx], [-hy, hy], [hz_b, hz_b]), ([hx, hx], [-hy, hy], [hz_b, hz_b]),
        ([-hx, -hx], [-hy, -hy], [-hz_b, hz_b]), ([hx, hx], [-hy, -hy], [-hz_b, hz_b]),
        ([-hx, -hx], [hy, hy], [-hz_b, hz_b]), ([hx, hx], [hy, hy], [-hz_b, hz_b]),
    ]
    for ex, ey, ez in box_edges:
        px, py = proj_fn(np.column_stack([ex, ey, ez]))
        ax.plot(px, py, color="#FFFFFF", lw=0.75, alpha=0.35)

    def _pick_ticks(v0: float, v1: float, nbins: int):
        raw = MaxNLocator(nbins=nbins).tick_values(v0, v1)
        vals = [float(v) for v in raw if v0 + 1e-9 * (v1 - v0) <= v <= v1 - 1e-9 * (v1 - v0)]
        step = abs(vals[1] - vals[0]) if len(vals) >= 2 else abs(v1 - v0)
        return vals, step

    def _fmt_tick(v: float, step: float) -> str:
        if abs(v) < 1e-9 * max(step, 1.0):
            return "0"
        return f"{v:.0f}" if step >= 1.0 else f"{v:g}"

    def _edge_angle(p0_3, p1_3) -> float:
        px, py = proj_fn([p0_3, p1_3])
        ang = math.degrees(math.atan2(float(py[1] - py[0]), float(px[1] - px[0])))
        if ang > 90.0:
            ang -= 180.0
        elif ang <= -90.0:
            ang += 180.0
        return ang

    xm0, xm1 = float(x_mm[0]), float(x_mm[-1])
    ym0, ym1 = float(y_mm[0]), float(y_mm[-1])
    zm0, zm1 = float(z_mm[0]), float(z_mm[-1])
    lx = max(xm1 - xm0, 1e-30)
    ly = max(ym1 - ym0, 1e-30)
    lz = max(zm1 - zm0, 1e-30)

    # Front-left bottom edge: x [Mm] (y = -hy, z = -hz_b, ticks outward along -y)
    tx_vals, tx_step = _pick_ticks(xm0, xm1, 5)
    tlen_y = 0.032 * 2.0 * hy
    lbl_off_y = 0.072 * 2.0 * hy
    for tv in tx_vals:
        xb = -hx + ((tv - xm0) / lx) * 2.0 * hx
        px, py = proj_fn([[xb, -hy, -hz_b], [xb, -hy - tlen_y, -hz_b]])
        ax.plot(px, py, color=th["sub_fg"], lw=0.8, alpha=0.85, clip_on=False)
        pl = proj_fn([[xb, -hy - lbl_off_y, -hz_b]])
        ax.text(pl[0][0], pl[1][0], _fmt_tick(tv, tx_step), color=th["sub_fg"],
                fontsize=9.6, ha="right", va="top", clip_on=False)
    ang_x = _edge_angle([-hx, -hy, -hz_b], [hx, -hy, -hz_b])
    px_lbl = proj_fn([[0.0, -hy - 0.31 * 2.0 * hy, -hz_b]])
    ax.text(px_lbl[0][0], px_lbl[1][0], "$x$ [Mm]", color=th["fg"], fontsize=10.8,
            ha="center", va="center", rotation=ang_x, clip_on=False)

    # Front-right bottom edge: y [Mm] (x = +hx, z = -hz_b, ticks outward along +x)
    ty_vals, ty_step = _pick_ticks(ym0, ym1, 5)
    tlen_x = 0.032 * 2.0 * hx
    lbl_off_x = 0.072 * 2.0 * hx
    for tv in ty_vals:
        yb = -hy + ((tv - ym0) / ly) * 2.0 * hy
        px, py = proj_fn([[hx, yb, -hz_b], [hx + tlen_x, yb, -hz_b]])
        ax.plot(px, py, color=th["sub_fg"], lw=0.8, alpha=0.85, clip_on=False)
        pl = proj_fn([[hx + lbl_off_x, yb, -hz_b]])
        ax.text(pl[0][0], pl[1][0], _fmt_tick(tv, ty_step), color=th["sub_fg"],
                fontsize=9.6, ha="left", va="top", clip_on=False)
    ang_y = _edge_angle([hx, -hy, -hz_b], [hx, hy, -hz_b])
    py_lbl = proj_fn([[hx + 0.31 * 2.0 * hx, 0.0, -hz_b]])
    ax.text(py_lbl[0][0], py_lbl[1][0], "$y$ [Mm]", color=th["fg"], fontsize=10.8,
            ha="center", va="center", rotation=ang_y, clip_on=False)

    # Far-right vertical edge: z [Mm] (x = +hx, y = +hy, horizontal ticks to the right)
    tz_vals, tz_step = _pick_ticks(zm0, zm1, 6)
    z_strs = [_fmt_tick(tv, tz_step) for tv in tz_vals]
    max_chars = max((len(s) for s in z_strs), default=3)
    for tv, zs in zip(tz_vals, z_strs):
        zb = -hz_b + ((tv - zm0) / lz) * 2.0 * hz_b
        pz = proj_fn([[hx, hy, zb]])
        xp, yp = float(pz[0][0]), float(pz[1][0])
        ax.plot([xp, xp + 6.0], [yp, yp], color=th["sub_fg"], lw=0.8, alpha=0.85, clip_on=False)
        ax.text(xp + 10.0, yp, zs, color=th["sub_fg"], fontsize=9.6,
                ha="left", va="center", clip_on=False)
    pz_mid = proj_fn([[hx, hy, 0.0]])
    ax.text(float(pz_mid[0][0]) + 16.0 + 7.2 * max_chars, float(pz_mid[1][0]), "$z$ [Mm]",
            color=th["fg"], fontsize=10.8, ha="left", va="center", rotation=90.0, clip_on=False)


CLV_MUS_CURVE: Tuple[float, ...] = (1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.20, 0.12)
CLV_MUS_IMG: Tuple[float, ...] = (1.0, 0.70, 0.40, 0.20)


def clv_1d_reference(ref, opa, mus: Sequence[float] = CLV_MUS_CURVE, substeps: int = 0) -> np.ndarray:
    """Bolometric center-to-limb darkening I(mu) / I(1) of the 1D reference model, with the opacity bins, source
    functions and ray solution of the 3D curve (one plane-parallel column), so that the two differ only by the
    structure. (Until 2026-12-22 the grey integral of sigma T^4 / pi over tau_Ross, which mixed grey against binned
    opacities into the comparison.) opa: the run's BinnedOpacity (host arrays); substeps: rt_substeps of a run with
    rt_ray_sampling = "lookup" (ray_tables.py), 0 for "linear"."""
    o = np.argsort(np.asarray(ref.z, dtype=np.float64))
    z, T, P, rho = (np.asarray(a, dtype=np.float64)[o] for a in (ref.z, ref.T, ref.P_gas, ref.rho))
    chi = np.asarray(opa.kappa(np, T, P)) * rho                    # (n_bin, nz) [1/cm]
    S = np.asarray(opa.planck(np, T))
    g_top = 10.0 ** float(ref.logg) * (float(ref.R1) / (float(ref.R1) + z[-1])) ** 2
    tau_top = chi[:, -1] * P[-1] / (rho[-1] * g_top)
    chi, S, tau_top = chi[:, :, None, None], S[:, :, None, None], tau_top[:, None, None]
    ray = None
    if substeps > 0:
        from .ray_tables import RayTables
        ray = RayTables(np, opa, substeps).set_state(*(a[:, None, None] for a in (T, P, rho)), chi, tau_top)
    out = np.array([float(_oblique_intensity_numpy(np, chi, S, tau_top, z, 1.0, 1.0, float(m), ray=ray)[0, 0])
                    for m in mus], dtype=np.float64)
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
                             mus: np.ndarray, phi: float = 0.35, ray=None) -> np.ndarray:
    """Bolometric emergent intensities (n_mu, nx, ny) along inclined rays (mus, phi), each pixel at the point where its
    ray crosses z = 0, so the granules of all mu line up (until 2026-12-22 where it crossed the bottom of the box).

    Uses the fused CUDA kernel (``gpu_rt.oblique_intensities``) on GPU, the multi-core Numba kernel
    (``cpu_numba.oblique_intensities``) on CPU when available, and falls back to the NumPy layer-by-layer loop.
    ray: ray_tables.RayTables with the state of the gas (rt_ray_sampling = "lookup": T, P, rho interpolated to the ray,
    tables looked up there, sub-steps); None = chi and S interpolated in the logarithm, one step per level interval."""
    from .gpu_ops import is_cupy

    mus_a = np.asarray(mus, dtype=np.float64)
    if len(mus_a) == 0:
        return np.empty((0, int(chi.shape[2]), int(chi.shape[3])), dtype=np.float64)

    if len(z) >= 2:
        if is_cupy(xp):
            from .gpu_rt import oblique_intensities as gpu_oblique
            return gpu_oblique(chi, S, tau_top, z, dx, dy, mus_a, phi=phi, ray=ray)
        from .cpu_numba import available as numba_ok, oblique_intensities as cpu_oblique
        if numba_ok():
            return cpu_oblique(chi, S, tau_top, z, dx, dy, mus_a, phi=phi, ray=ray)

    return np.stack([_oblique_intensity_numpy(xp, chi, S, tau_top, z, dx, dy, float(m), phi=phi, ray=ray)
                     for m in mus_a], axis=0)


def _shift_log_dev(xp, arr, sx: float, sy: float):
    """_shift_plane_dev in the logarithm, for the chi and S of inclined rays: the opacities of neighbouring columns
    differ by orders of magnitude, and mixed linearly a 2% share of a hot column makes a cool one many times more
    opaque: <I> jumped down by 2% from mu = 1 to 0.999 and by 13% to 0.85 in a 32^2 Sun (until 2026-12-22)."""
    return xp.exp(_shift_plane_dev(xp, xp.log(xp.maximum(arr, 1e-300)), sx, sy))


def _oblique_intensity_numpy(xp, chi, S, tau_top, z: np.ndarray, dx: float, dy: float,
                             mu: float, phi: float = 0.35, ray=None) -> np.ndarray:
    """Fallback bolometric emergent intensity along one inclined ray (mu, phi), streamed layer-by-layer on xp."""
    from .backend import to_numpy
    from .rt import _log_mean

    nz = len(z)
    tan_t = math.sqrt(max(1.0 - mu * mu, 0.0)) / mu
    zc = z - min(max(0.0, float(z[0])), float(z[-1]))        # pixel = where the ray crosses z = 0 (the surface)
    dx_s = zc * tan_t * math.cos(phi) / dx
    dy_s = zc * tan_t * math.sin(phi) / dy
    dz_step = np.diff(z) / mu

    if ray is not None:                                    # tables looked up on the ray, sub-steps (ray_tables.py)
        def pt(k):
            return ray.point(*(_shift_plane_dev(xp, a[k], float(dx_s[k]), float(dy_s[k])) for a in (ray.LT, ray.LP, ray.LR)))
        A = pt(0)
        q = None
        for k in range(1, nz):
            B = pt(k)
            E, up, _, tau = ray.compose(A, B, 0.0, float(dz_step[k - 1]))
            if q is None:
                q = xp.maximum(-(B[5] - A[5]) / xp.maximum(tau, 1.0), -A[5])
            q = q * E - up
            A = B
        tt = xp.exp(A[3]) * _shift_plane_dev(xp, ray.H, float(dx_s[-1]), float(dy_s[-1])) / mu
        return np.asarray(to_numpy(xp.sum(xp.maximum(A[5] + q * xp.exp(-tt), 0.0), axis=0)), dtype=np.float64)

    c0 = _shift_log_dev(xp, chi[:, 0], float(dx_s[0]), float(dy_s[0]))
    s0 = _shift_log_dev(xp, S[:, 0], float(dx_s[0]), float(dy_s[0]))
    c1 = _shift_log_dev(xp, chi[:, 1], float(dx_s[1]), float(dy_s[1]))
    s1 = _shift_log_dev(xp, S[:, 1], float(dx_s[1]), float(dy_s[1]))
    dt0 = _log_mean(xp, c0, c1) * float(dz_step[0])
    q = xp.maximum(-(s1 - s0) / xp.maximum(dt0, 1.0), -s0)

    c_prev, s_prev = c0, s0
    for k in range(1, nz):
        if k == 1:
            c_cur, s_cur = c1, s1
            dt = dt0
        else:
            c_cur = _shift_log_dev(xp, chi[:, k], float(dx_s[k]), float(dy_s[k]))
            s_cur = _shift_log_dev(xp, S[:, k], float(dx_s[k]), float(dy_s[k]))
            dt = _log_mean(xp, c_prev, c_cur) * float(dz_step[k - 1])
        ex = xp.exp(-dt)
        phi_e = xp.where(dt > 1e-6, -xp.expm1(-dt) / xp.maximum(dt, 1e-300), 1.0 - 0.5 * dt)
        q = q * ex - (s_cur - s_prev) * phi_e
        c_prev, s_prev = c_cur, s_cur

    tt_s = _shift_log_dev(xp, tau_top, float(dx_s[-1]), float(dy_s[-1])) / mu
    I_b = s_prev + q * xp.exp(-tt_s)
    return np.asarray(to_numpy(xp.sum(xp.maximum(I_b, 0.0), axis=0)), dtype=np.float64)


def _oblique_intensity_dev(xp, chi, S, tau_top, z: np.ndarray, dx: float, dy: float,
                           mu: float, phi: float = 0.35) -> np.ndarray:
    """Bolometric emergent intensity along inclined ray (mu, phi) using fused GPU/Numba kernels when available."""
    return _oblique_intensities_dev(xp, chi, S, tau_top, z, dx, dy, np.array([float(mu)], dtype=np.float64),
                                    phi=phi)[0]


GRANULE_RMS = 0.10            # rms of the smoothed I / <I> from which on the granule thresholds are the full ones


def _granule_cells(I_rel: np.ndarray, vz_tau1: np.ndarray) -> Tuple[np.ndarray, int]:
    """Granule segmentation of the periodic intensity map I_rel (nx, ny): every bright pixel belongs to the nearest
    intensity maximum. Returns (cell number of every pixel, 0 = lane; number of cells).

    One seed pixel per maximum. Until 2026-12-24 every pixel of a flat maximum was a seed, and in the uniform image of
    the first frame that is every pixel: nx^2 ny^2 distances (~10 GB at 128^2, ~55 GB at 196^2, ~150 GB at 256^2)."""
    from scipy.ndimage import gaussian_filter, label, maximum_filter

    nx, ny = I_rel.shape
    I_sm = gaussian_filter(I_rel, sigma=max(nx / 42.0, 1.8), mode="wrap")
    if float(np.ptp(I_sm)) < 1.0e-6:                       # uniform surface (start of a run): no granules
        return np.zeros((nx, ny), dtype=np.int32), 0
    vz_sm = gaussian_filter(vz_tau1, sigma=max(nx / 42.0, 1.5), mode="wrap")
    # brighter than 0.93, or than 0.85 where the gas rises: values for a smoothed contrast of GRANULE_RMS (Sun, giants),
    # scaled down with the contrast of the star. (Until 2026-12-25 fixed: in a red dwarf, contrast < 1%, the whole
    # surface with all its lanes counted as granules)
    f = min(float(np.std(I_sm)) / GRANULE_RMS, 1.0)
    vz_min = min(0.4, 0.3 * float(np.std(vz_sm)))
    gran_mask = (I_sm > 1.0 - 0.07 * f) | ((I_sm > 1.0 - 0.15 * f) & (vz_sm > vz_min))
    seed_sz = max(int(round(nx / 7.0)) | 1, 7)
    loc_max = (I_sm == maximum_filter(I_sm, size=seed_sz, mode="wrap")) & gran_mask
    seeds, n_seeds = label(loc_max)
    if n_seeds == 0:
        return label(gran_mask)
    first = np.unique(seeds, return_index=True)[1][1:]     # first pixel of maximum 1, 2, ...
    sy, sx = np.unravel_index(first, seeds.shape)
    gy, gx = np.where(gran_mask)
    dx_p = np.abs(gx[:, None] - sx[None, :])
    dx_p = np.minimum(dx_p, ny - dx_p)
    dy_p = np.abs(gy[:, None] - sy[None, :])
    dy_p = np.minimum(dy_p, nx - dy_p)
    seg = np.zeros((nx, ny), dtype=np.int32)
    seg[gy, gx] = np.argmin(dx_p * dx_p + dy_p * dy_p, axis=1) + 1
    return seg, n_seeds


def _bottom_layer(xp, lt3d, lt_min: float, margin: int) -> int:
    """Lowest layer needed for vertical rays: margin layers below the one where every column has log tau_Ross >= lt_min.
    (Until 2026-12-25 the median column decided: the shallowest columns of a corrugated giant were cut off above their
    photosphere, at log tau = -0.6 in Arcturus.)"""
    from .backend import to_numpy
    lt = np.asarray(to_numpy(xp.min(lt3d, axis=(1, 2))), dtype=np.float64)
    k = np.nonzero(lt >= lt_min)[0]
    return max(0, int(k[-1]) - margin) if len(k) else 0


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
    mu_curv: Optional[float] = None,
    ray=None,
    axis_limits: Optional[Dict[str, object]] = None,
    g_z: Optional[np.ndarray] = None,
    dz: Optional[np.ndarray] = None,
    teff_in: float = 5777.0,
    F_top_r1: Optional[float] = None,
    mono_opa=None,
) -> Dict[str, object]:
    """Extract compact host-NumPy payloads for enabled extra movies + tau_xz in one pass over log_tau_3d.

    Only computes fields required by plots present in ``enabled``; transfers only compact 2D slices and 1D/2D
    histograms to the host / FrameWriter workers. mono_opa: mono_opacity.MonoOpacity (needed for multi_wavelength).
    """
    from .backend import to_numpy

    en = set(enabled) if enabled is not None else {"tomography", "cutaway3d", "T_tau_phase"}
    rho, vx, vy, vz, e, P, T = prims[:7]
    g1 = prims[7] if len(prims) > 7 else None
    nz, nx, ny = T.shape

    need_lt = bool(need_tau_xz or (en & {"tomography", "cutaway3d", "T_tau_phase",
                                         "shocks_vorticity", "power_spectrum", "radiative_engine",
                                         "convection_budget", "spectral_line", "waves_stability",
                                         "granule_census", "multi_wavelength", "mlt_thermo"}))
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

    if lt3d is not None and z_tau1_mm is None and (en & {"cutaway3d", "shocks_vorticity", "radiative_engine",
                                                        "convection_budget", "waves_stability", "mlt_thermo"}):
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
            "relief_lim_km": None if axis_limits is None else axis_limits.get("relief_lim_km"),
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
            xp, chi, S, tau_top, z, dx, dy, mus_c[oblique_idx], phi=0.35, ray=ray) if oblique_idx else None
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
            "clv_c_lim": None if axis_limits is None else axis_limits.get("clv_c_lim"),
            "mu_curv": mu_curv,        # below it the curvature of the star matters (the rays are plane-parallel)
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
            "ma_lim": None if axis_limits is None else axis_limits.get("ma_lim"),
            "pt_lim": None if axis_limits is None else axis_limits.get("pt_lim"),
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
        v_fl = vz_tau1.ravel()
        i_fl = I_rel.ravel()
        v_lim_p = (float(axis_limits.get("vz_lim", 12.0)) if axis_limits
                   else max(float(np.percentile(np.abs(v_fl), 99.0)), 4.0))
        i_lo_p = float(axis_limits.get("pwr_i_lo", 0.40)) if axis_limits else float(np.percentile(i_fl, 0.5))
        i_hi_p = float(axis_limits.get("pwr_i_hi", 1.60)) if axis_limits else float(np.percentile(i_fl, 99.5))
        H2, xe, ye = np.histogram2d(v_fl, i_fl, bins=(64, 64), range=[[-v_lim_p, v_lim_p], [i_lo_p, i_hi_p]])
        H2n = H2 / max(float(np.max(H2)), 1.0)
        quads = (
            100.0 * float(np.mean((v_fl > 0.0) & (i_fl > 1.0))),   # bright upflows
            100.0 * float(np.mean((v_fl < 0.0) & (i_fl > 1.0))),   # bright downflows
            100.0 * float(np.mean((v_fl < 0.0) & (i_fl < 1.0))),   # dark lanes
            100.0 * float(np.mean((v_fl > 0.0) & (i_fl < 1.0))),   # dark upflows
        )
        out["power_spectrum"] = {
            "k_cen": k_cen,
            "P_I": P_I,
            "P_v": P_v_surf,
            "E_kz": E_kz.astype(np.float32),
            "f_up": f_up,
            "vz_tau1": vz_tau1,
            "vz_lim": None if axis_limits is None else axis_limits.get("vz_lim"),
            "H2n": H2n.astype(np.float32),
            "xe": xe,
            "ye": ye,
            "quads": quads,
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

    # 8. Convective energy transport, buoyancy work & vertical flux budget
    if "convection_budget" in en and lt3d is not None and z is not None:
        F_star = 5.670374419e-5 * float(teff_in) ** 4
        h_spec = e + P / xp.maximum(rho, 1e-300)
        h_mean = xp.mean(h_spec, axis=(1, 2), keepdims=True)
        rho_mean = xp.mean(rho, axis=(1, 2), keepdims=True)
        v2_c = vx * vx + vy * vy + vz * vz
        fe_3d = rho * vz * (h_spec - h_mean)
        fk_3d = 0.5 * rho * v2_c * vz
        gz_arr = (np.asarray(g_z, dtype=np.float64) if g_z is not None
                  else np.full(nz, 27400.0, dtype=np.float64))
        gz_d = xp.asarray(gz_arr)[:, None, None]
        wb_xz = np.asarray(to_numpy((-gz_d * vz * (rho - rho_mean))[:, :, 0]), dtype=np.float64)
        fe_xz = np.asarray(to_numpy(fe_3d[:, :, 0]), dtype=np.float64) / F_star
        F_enth_prof = np.asarray(to_numpy(xp.mean(fe_3d, axis=(1, 2))), dtype=np.float64) / F_star
        F_kin_prof = np.asarray(to_numpy(xp.mean(fk_3d, axis=(1, 2))), dtype=np.float64) / F_star
        if Q_rad is not None:
            dz_v = np.asarray(dz, dtype=np.float64) if dz is not None else np.gradient(z)
            Qm = np.asarray(to_numpy(xp.mean(Q_rad, axis=(1, 2))), dtype=np.float64)
            qdz = Qm * dz_v
            above = np.cumsum(qdz[::-1])[::-1] - qdz
            ft_r1 = float(F_top_r1) if (F_top_r1 is not None and math.isfinite(F_top_r1)) else F_star
            F_rad_prof = (ft_r1 + above + 0.5 * qdz - 0.5 * qdz[-1]) / F_star
        else:
            F_rad_prof = np.full(nz, np.nan, dtype=np.float64)
        hp_cm = float(axis_limits.get("Hp_cm", 1.5e7)) if axis_limits else 1.5e7
        z_sub = max(-1.5 * hp_cm, 0.45 * float(z[0]))
        k_sub = int(np.argmin(np.abs(z - z_sub)))
        fkin_map = np.asarray(to_numpy(fk_3d[k_sub]), dtype=np.float64) / F_star
        out["convection_budget"] = {
            "fe_xz": fe_xz,
            "wb_xz": wb_xz,
            "fkin_map": fkin_map,
            "z_sub_mm": float(z[k_sub]) / MM,
            "z_tau1_xz": z_tau1_mm[:, 0],
            "F_enth": F_enth_prof,
            "F_kin": F_kin_prof,
            "F_rad": F_rad_prof,
            "flux_lo": None if axis_limits is None else axis_limits.get("flux_lo"),
            "flux_hi": None if axis_limits is None else axis_limits.get("flux_hi"),
        }

    # 9. Synthetic 3D LTE spectral line profiles, C-shape bisector & Dopplergram
    if "spectral_line" in en and lt3d is not None and z is not None and eos_tab is not None:
        k_B = 1.380649e-16
        m_Fe = 55.845 * 1.6735575e-24
        h_nu_kB = (6.62607015e-27 * (2.99792458e10 / 550.0e-7)) / k_B
        chi_ion_kB = (7.9024 * 1.602176634e-12) / k_B
        chi_exc_kB = (3.0 * 1.602176634e-12) / k_B
        # Restrict line synthesis to the active photosphere (log tau <= 1.6 in every column)
        k_bot = _bottom_layer(xp, lt3d, 1.6, 1)
        T_s = T[k_bot:]
        rho_s = rho[k_bot:]
        e_s = e[k_bot:]
        vz_s = vz[k_bot:] / 1.0e5
        # continuum: the most transparent quarter of the wavelengths of the 550 nm band (until 2026-12-25 the opacity bin
        # that forms deepest, whose opacity is 2.5 (Arcturus) to 5 times (3000 K dwarf) smaller than that at 550 nm)
        cc_s = (chi[0, k_bot:] if mono_opa is None else
                mono_opa.kappa(xp, MWL_LAMS_NM.index(550.0), 0, T_s, P[k_bot:]) * rho_s)
        T_safe = xp.maximum(T_s, 500.0)
        B550 = 1.0 / xp.expm1(xp.clip(h_nu_kB / T_safe, 1e-4, 200.0))
        # Electron density lookup on host (eos_tab.electron_density) over active layers only
        rho_sh = np.asarray(to_numpy(rho_s), dtype=np.float64)
        e_sh = np.asarray(to_numpy(e_s), dtype=np.float64)
        ne_sh = eos_tab.electron_density(rho_sh, e_sh)
        if ne_sh is None:
            ne_s = xp.maximum(P[k_bot:] / (k_B * T_safe) * 1.0e-4, 1.0)
        else:
            ne_s = xp.maximum(xp.asarray(ne_sh), 1.0)
        Pe_s = ne_s * k_B * T_safe
        saha = (0.666 * (T_safe ** 2.5) / xp.maximum(Pe_s, 1e-10)) * xp.exp(-chi_ion_kB / T_safe)
        f_FeI = 1.0 / (1.0 + saha)
        v_D = xp.sqrt(2.0 * k_B * T_safe / m_Fe) / 1.0e5
        vw_s = xp.sqrt(v_D * v_D + 0.36)
        eta_shape = (rho_s * f_FeI * xp.exp(-chi_exc_kB / T_safe)) / xp.maximum(v_D, 0.2)
        k_m = max(0, min(k_surf - k_bot, int(T_s.shape[0]) - 1))
        norm_eta = float(to_numpy(xp.median(cc_s[k_m] / xp.maximum(eta_shape[k_m], 1e-300))))
        eb_s = eta_shape * norm_eta
        spec_v_lim = float(axis_limits.get("spec_v_lim", 16.0)) if axis_limits else 16.0
        v_grid = np.linspace(-spec_v_lim, spec_v_lim, 73, dtype=np.float64)
        dz_s = np.diff(z[k_bot:])

        Iv_w, Iv_s, Ic_3d = _synth_diagnostic_lines_dev(xp, B550, cc_s, eb_s, vw_s, vz_s, dz_s, v_grid, 3.5, 35.0)
        # 1D horizontally averaged static atmosphere reference (tiny 1x1 column)
        T1 = np.asarray(to_numpy(xp.mean(T_safe, axis=(1, 2))), dtype=np.float64)[:, None, None]
        B1 = 1.0 / np.expm1(np.clip(h_nu_kB / T1, 1e-4, 200.0))
        cc1 = np.exp(np.asarray(to_numpy(xp.mean(xp.log(xp.maximum(cc_s, 1e-300)), axis=(1, 2))), dtype=np.float64))[:, None, None]
        eb1 = np.exp(np.asarray(to_numpy(xp.mean(xp.log(xp.maximum(eb_s, 1e-300)), axis=(1, 2))), dtype=np.float64))[:, None, None]
        vw1 = np.asarray(to_numpy(xp.mean(vw_s, axis=(1, 2))), dtype=np.float64)[:, None, None]
        _, Iv_s1, Ic_1d = _synth_diagnostic_lines_dev(np, B1, cc1, eb1, vw1, np.zeros_like(T1), dz_s, v_grid, 3.5, 35.0)

        Ic_mean = max(float(np.mean(Ic_3d)), 1e-300)
        prof_weak = np.mean(Iv_w, axis=(1, 2)) / Ic_mean
        prof_strong = np.mean(Iv_s, axis=(1, 2)) / Ic_mean
        prof_1d = Iv_s1[:, 0, 0] / max(float(Ic_1d[0, 0]), 1e-300)
        vb_w, fb_w = _compute_bisector(v_grid, prof_weak)
        vb_s, fb_s = _compute_bisector(v_grid, prof_strong)

        # Parabolic sub-bin minimum per (x, y) pixel for line-core Dopplergram
        i_min = np.argmin(Iv_s, axis=0)
        ic_m = np.clip(i_min, 1, len(v_grid) - 2)
        ym1 = np.take_along_axis(Iv_s, (ic_m - 1)[None], axis=0)[0]
        y0 = np.take_along_axis(Iv_s, ic_m[None], axis=0)[0]
        yp1 = np.take_along_axis(Iv_s, (ic_m + 1)[None], axis=0)[0]
        den_p = ym1 - 2.0 * y0 + yp1
        sh_p = np.where(np.abs(den_p) > 1e-30, 0.5 * (ym1 - yp1) / den_p, 0.0)
        v_dopp = v_grid[ic_m] + np.clip(sh_p, -0.5, 0.5) * float(v_grid[1] - v_grid[0])

        p85, p15 = np.percentile(Ic_3d, [85.0, 15.0])
        m_gran = Ic_3d >= p85
        m_lane = Ic_3d <= p15
        prof_gran = (np.mean(Iv_s[:, m_gran], axis=1) / max(float(np.mean(Ic_3d[m_gran])), 1e-300)
                     if np.any(m_gran) else prof_strong)
        prof_lane = (np.mean(Iv_s[:, m_lane], axis=1) / max(float(np.mean(Ic_3d[m_lane])), 1e-300)
                     if np.any(m_lane) else prof_strong)
        out["spectral_line"] = {
            "v_grid": v_grid,
            "prof_weak": prof_weak,
            "prof_strong": prof_strong,
            "prof_1d": prof_1d,
            "vb_weak": vb_w,
            "fb_weak": fb_w,
            "vb_strong": vb_s,
            "fb_strong": fb_s,
            "v_dopp": v_dopp.astype(np.float32),
            "prof_gran": prof_gran,
            "prof_lane": prof_lane,
            "v_lim": spec_v_lim,
            "dopp_min": 0.4 * float(axis_limits["vz_lim"]) if axis_limits and axis_limits.get("slow") else 2.5,
            "bis_lo": None if axis_limits is None else axis_limits.get("bis_lo"),
            "bis_hi": None if axis_limits is None else axis_limits.get("bis_hi"),
        }

    # 10. 3D volumetric subsurface plumes, vortex tubes & supersonic shocks (resampled to min(n, 96) uniform box)
    if "plume_3d" in en and z is not None and dx > 0.0 and dy > 0.0 and eos_tab is not None:
        n_uz = min(nz, 96)
        n_ux = min(nx, 96)
        n_uy = min(ny, 96)
        zu = np.linspace(float(z[0]), float(z[-1]), n_uz)
        idx_z = np.interp(zu, z, np.arange(nz))
        k0_u = np.clip(np.floor(idx_z).astype(np.int64), 0, nz - 2)
        fz_u = xp.asarray((idx_z - k0_u)[:, None, None])
        k0_d = xp.asarray(k0_u)
        ix_u = xp.asarray(np.round(np.linspace(0, nx - 1, n_ux)).astype(np.int64))
        iy_u = xp.asarray(np.round(np.linspace(0, ny - 1, n_uy)).astype(np.int64))

        def _vol_resample(a3):
            az = (1.0 - fz_u) * a3[k0_d] + fz_u * a3[k0_d + 1]
            return np.asarray(to_numpy(az[:, ix_u, :][:, :, iy_u]), dtype=np.float32)

        # Entropy deficit standardized per layer (host EOS lookup on compact uniform grid)
        rho_u = _vol_resample(rho).astype(np.float64)
        e_u = _vol_resample(e).astype(np.float64)
        if eos_tab.s is not None:
            lr_e, le_e = eos_tab.lrho, eos_tab.le
            ixe = np.clip((np.log10(np.maximum(rho_u, 1e-300)) - lr_e[0]) / (lr_e[1] - lr_e[0]), 0.0, len(lr_e) - 1.000001)
            iye = np.clip((np.log10(np.maximum(e_u + eos_tab.e_off, 1.0)) - le_e[0]) / (le_e[1] - le_e[0]), 0.0, len(le_e) - 1.000001)
            i0e, j0e = ixe.astype(np.int64), iye.astype(np.int64)
            fxe, fye = ixe - i0e, iye - j0e
            st_t = np.asarray(eos_tab.s, dtype=np.float64)
            s_u = ((1.0 - fxe) * ((1.0 - fye) * st_t[i0e, j0e] + fye * st_t[i0e, j0e + 1])
                   + fxe * ((1.0 - fye) * st_t[i0e + 1, j0e] + fye * st_t[i0e + 1, j0e + 1]))
        else:
            s_u = np.log(np.maximum(e_u, 1.0)) - (2.0 / 3.0) * np.log(np.maximum(rho_u, 1e-300))
        s_m = np.mean(s_u, axis=(1, 2), keepdims=True)
        s_sd = np.maximum(np.std(s_u, axis=(1, 2), keepdims=True), 1e-30)
        ds_u = ((s_u - s_m) / s_sd).astype(np.float32)
        vz_u = (_vol_resample(vz) / 1.0e5).astype(np.float32)

        # 3D vorticity magnitude and Mach number on xp -> uniform box
        dvz_dy = (xp.roll(vz, -1, axis=2) - xp.roll(vz, 1, axis=2)) / (2.0 * dy)
        dvz_dx = (xp.roll(vz, -1, axis=1) - xp.roll(vz, 1, axis=1)) / (2.0 * dx)
        dvy_dx = (xp.roll(vy, -1, axis=1) - xp.roll(vy, 1, axis=1)) / (2.0 * dx)
        dvx_dy = (xp.roll(vx, -1, axis=2) - xp.roll(vx, 1, axis=2)) / (2.0 * dy)
        # Central z-derivative on stretched grid
        dz_g = xp.asarray(np.gradient(z))[:, None, None]
        dvy_dz = xp.empty_like(vy)
        dvx_dz = xp.empty_like(vx)
        dvy_dz[1:-1] = (vy[2:] - vy[:-2]) / (2.0 * dz_g[1:-1])
        dvy_dz[0] = (vy[1] - vy[0]) / max(float(z[1] - z[0]), 1e-30)
        dvy_dz[-1] = (vy[-1] - vy[-2]) / max(float(z[-1] - z[-2]), 1e-30)
        dvx_dz[1:-1] = (vx[2:] - vx[:-2]) / (2.0 * dz_g[1:-1])
        dvx_dz[0] = (vx[1] - vx[0]) / max(float(z[1] - z[0]), 1e-30)
        dvx_dz[-1] = (vx[-1] - vx[-2]) / max(float(z[-1] - z[-2]), 1e-30)
        om_mag = xp.sqrt((dvz_dy - dvy_dz) ** 2 + (dvx_dz - dvz_dx) ** 2 + (dvy_dx - dvx_dy) ** 2)
        om_u_raw = _vol_resample(om_mag)
        om_p90 = np.maximum(np.percentile(om_u_raw, 90.0, axis=(1, 2), keepdims=True), 1e-30)
        om_u = (om_u_raw / om_p90).astype(np.float32)

        v2_p = vx * vx + vy * vy + vz * vz
        g1_p = g1 if g1 is not None else 5.0 / 3.0
        ma_u = _vol_resample(xp.sqrt(v2_p) / xp.sqrt(xp.maximum(g1_p * P / xp.maximum(rho, 1e-300), 1.0)))
        z0_frac = float(np.clip((0.0 - float(z[0])) / max(float(z[-1] - z[0]), 1e-30), 0.0, 1.0))
        out["plume_3d"] = {
            "ds_u": ds_u,
            "vz_u": vz_u,
            "om_u": om_u,
            "ma_u": ma_u,
            "z0_frac": z0_frac,
        }

    # 11. Acoustic pressure waves, reverse granulation & asteroseismic stability cavities
    if "waves_stability" in en and lt3d is not None and z is not None:
        if T_tau1 is None:
            T_tau1 = np.asarray(to_numpy(_slice_on_tau_dev(xp, lt3d, T, 0.0)), dtype=np.float64)
        P_m = xp.mean(P, axis=(1, 2), keepdims=True)
        T_m = xp.mean(T, axis=(1, 2), keepdims=True)
        dp_xz = 100.0 * np.asarray(to_numpy(((P - P_m) / xp.maximum(P_m, 1e-300))[:, :, 0]), dtype=np.float64)
        dt_xz = 100.0 * np.asarray(to_numpy(((T - T_m) / xp.maximum(T_m, 1e-300))[:, :, 0]), dtype=np.float64)

        # Horizontal Pearson correlations r(T(z), vz(z)) and r(T(z), T(tau=1)) on xp
        T_c = T - T_m
        vz_c = vz - xp.mean(vz, axis=(1, 2), keepdims=True)
        T1_d = xp.asarray(T_tau1 - float(np.mean(T_tau1)))
        tn = xp.maximum(xp.sqrt(xp.sum(T_c * T_c, axis=(1, 2))), 1e-30)
        vn = xp.maximum(xp.sqrt(xp.sum(vz_c * vz_c, axis=(1, 2))), 1e-30)
        t1n = max(float(np.sqrt(np.sum((T_tau1 - np.mean(T_tau1)) ** 2))), 1e-30)
        r_Tvz = np.asarray(to_numpy(xp.sum(T_c * vz_c, axis=(1, 2)) / (tn * vn)), dtype=np.float64)
        r_TT1 = np.asarray(to_numpy(xp.sum(T_c * T1_d[None], axis=(1, 2)) / (tn * t1n)), dtype=np.float64)

        # Brunt-Vaisala N^2 and acoustic cutoff nu_ac from 1D horizontal means
        P_1d = np.asarray(to_numpy(xp.mean(P, axis=(1, 2))), dtype=np.float64)
        rho_1d = np.asarray(to_numpy(xp.mean(rho, axis=(1, 2))), dtype=np.float64)
        g1_1d = (np.asarray(to_numpy(xp.mean(g1, axis=(1, 2))), dtype=np.float64)
                 if g1 is not None else np.full(nz, 5.0 / 3.0, dtype=np.float64))
        gz_arr = (np.asarray(g_z, dtype=np.float64) if g_z is not None
                  else np.full(nz, 27400.0, dtype=np.float64))
        dlnP_dz = np.gradient(np.log(np.maximum(P_1d, 1e-300)), z)
        dlnr_dz = np.gradient(np.log(np.maximum(rho_1d, 1e-300)), z)
        N2 = gz_arr * (dlnP_dz / np.maximum(g1_1d, 1.0) - dlnr_dz)
        nu_BV_hz = np.sign(N2) * np.sqrt(np.abs(N2)) / (2.0 * math.pi)
        cs_1d = np.sqrt(np.maximum(g1_1d * P_1d / np.maximum(rho_1d, 1e-300), 1.0))
        Hp_1d = np.maximum(P_1d / np.maximum(rho_1d * gz_arr, 1e-300), 1.0)
        nu_ac_hz = cs_1d / (4.0 * math.pi * Hp_1d)
        out["waves_stability"] = {
            "dp_xz": dp_xz,
            "dt_xz": dt_xz,
            "z_tau1_xz": z_tau1_mm[:, 0],
            "r_Tvz": r_Tvz,
            "r_TT1": r_TT1,
            "nu_BV_hz": nu_BV_hz,
            "nu_ac_hz": nu_ac_hz,
            "nu_unit": None if axis_limits is None else axis_limits.get("nu_unit"),
            "nu_scale": None if axis_limits is None else axis_limits.get("nu_scale"),
            "nu_lim": None if axis_limits is None else axis_limits.get("nu_lim"),
        }

    # 12. Granule morphology segmentation, equivalent-diameter census & horizontal divergence
    if "granule_census" in en and lt3d is not None and I_top is not None and dx > 0.0 and dy > 0.0:
        I_rel_g = np.asarray(I_top, dtype=np.float64) / max(float(np.mean(I_top)), 1e-300)
        if vz_tau1 is None:
            vz_tau1 = np.asarray(to_numpy(_slice_on_tau_dev(xp, lt3d, vz, 0.0)), dtype=np.float64) / 1e5
        vx_t1 = np.asarray(to_numpy(_slice_on_tau_dev(xp, lt3d, vx, 0.0)), dtype=np.float64) / 1e5
        vy_t1 = np.asarray(to_numpy(_slice_on_tau_dev(xp, lt3d, vy, 0.0)), dtype=np.float64) / 1e5

        seg, n_seeds = _granule_cells(I_rel_g, vz_tau1)

        px_area_mm2 = (dx / MM) * (dy / MM)
        min_pix = max(6, int((nx * ny) // 1400))
        diams, mean_I, mean_vz = [], [], []
        for gid in range(1, n_seeds + 1):
            m = seg == gid
            npix = int(np.count_nonzero(m))
            if npix < min_pix:
                seg[m] = 0
                continue
            diams.append(2.0 * math.sqrt(npix * px_area_mm2 / math.pi))
            mean_I.append(float(np.mean(I_rel_g[m])))
            mean_vz.append(float(np.mean(vz_tau1[m])))
        bnd = (((seg != np.roll(seg, 1, axis=0)) | (seg != np.roll(seg, -1, axis=0))
                | (seg != np.roll(seg, 1, axis=1)) | (seg != np.roll(seg, -1, axis=1))) & (seg > 0))
        # horizontal derivatives at constant height, then the values on tau = 1 (until 2026-12-25 the derivative of the
        # velocities on the corrugated surface, which adds dv/dz x its slope: ~60% error in Arcturus)
        div_3d = ((xp.roll(vx, -1, axis=1) - xp.roll(vx, 1, axis=1)) / (2.0 * dx)
                  + (xp.roll(vy, -1, axis=2) - xp.roll(vy, 1, axis=2)) / (2.0 * dy))
        div_h = np.asarray(to_numpy(_slice_on_tau_dev(xp, lt3d, div_3d, 0.0)), dtype=np.float64)
        hp_mm = (float(axis_limits.get("Hp_cm", 1.5e7)) / MM) if axis_limits else (dx * nx / (40.0 * MM))
        out["granule_census"] = {
            "I_rel": I_rel_g.astype(np.float32),
            "bnd": bnd,
            "div_h": div_h.astype(np.float32),
            "vx_t1": vx_t1.astype(np.float32),
            "vy_t1": vy_t1.astype(np.float32),
            "diams": np.asarray(diams, dtype=np.float64),
            "mean_I": np.asarray(mean_I, dtype=np.float64),
            "mean_vz": np.asarray(mean_vz, dtype=np.float64),
            "Hp_mm": hp_mm,
            "gran_d_lim": None if axis_limits is None else axis_limits.get("gran_d_lim"),
            "vz_lim": None if axis_limits is None else axis_limits.get("vz_lim"),
            "slow": bool(axis_limits and axis_limits.get("slow")),
            "contrast_f": 1.0 if axis_limits is None else axis_limits.get("contrast_f", 1.0),
        }

    # 13. Multi-wavelength CIE 1931 true-color RGB, Near-IR H-band (1.64 um), contrast(lambda) & formation heights
    if "multi_wavelength" in en and lt3d is not None and z is not None and mono_opa is not None:
        k_bot_m = _bottom_layer(xp, lt3d, 2.2, 2)
        if g_z is not None:
            H_top_m = P[-1] / xp.maximum(rho[-1] * float(g_z[-1]), 1e-300)
        elif tau_top is not None:
            H_top_m = tau_top[0] / xp.maximum(chi[0, -1], 1e-300)
        else:
            H_top_m = xp.full((nx, ny), float(z[-1] - z[-2]), dtype=xp.float64)
        I_lams, cf_sub = _band_intensities(xp, mono_opa, T[k_bot_m:], P[k_bot_m:], rho[k_bot_m:], H_top_m,
                                           np.diff(z[k_bot_m:]), nsub=4)
        rgb_srgb = _cie_srgb_from_spectrum(I_lams[_CIE_VIS_SLICE])
        idx_uv = MWL_LAMS_NM.index(350.0)
        idx_h = MWL_LAMS_NM.index(1640.0)
        idx_co = MWL_LAMS_NM.index(4650.0)
        I_uv = I_lams[idx_uv] / max(float(np.mean(I_lams[idx_uv])), 1e-300)
        I_h = I_lams[idx_h] / max(float(np.mean(I_lams[idx_h])), 1e-300)
        I_co = I_lams[idx_co] / max(float(np.mean(I_lams[idx_co])), 1e-300)
        rms_c = np.array([100.0 * float(np.std(I_lams[i])) / max(float(np.mean(I_lams[i])), 1e-300)
                          for i in range(len(MWL_LAMS_NM))], dtype=np.float64)
        cf_sel_lams = (350.0, 550.0, 1640.0, 4650.0)
        cf_curves = {}
        for lk in cf_sel_lams:
            ii = MWL_LAMS_NM.index(lk)
            cf_f = np.zeros(nz, dtype=np.float64)
            cf_f[k_bot_m:] = cf_sub[ii]
            cf_f /= max(float(np.max(cf_f)), 1e-300)
            cf_curves[lk] = cf_f.astype(np.float32)
        hp_mm = (float(axis_limits.get("Hp_cm", 1.5e7)) / MM) if axis_limits else (float(z[-1] - z[0]) / (20.0 * MM))
        out["multi_wavelength"] = {
            "I_uv": I_uv.astype(np.float32),
            "rgb_srgb": rgb_srgb,
            "I_h": I_h.astype(np.float32),
            "I_co": I_co.astype(np.float32),
            "lams_nm": np.asarray(MWL_LAMS_NM, dtype=np.float64),
            "rms_contrast": rms_c,
            "cf_curves": cf_curves,
            "Hp_mm": hp_mm,
            "mwl_c_lim": None if axis_limits is None else axis_limits.get("mwl_c_lim"),
        }

    # 14. 3D MLT thermodynamics: adiabatic index Gamma_1, superadiabatic gradient & velocity asymmetry
    if "mlt_thermo" in en and lt3d is not None and z is not None:
        if g1 is not None:
            g1_xz = np.asarray(to_numpy(g1[:, :, 0]), dtype=np.float64)
            g1_1d = np.asarray(to_numpy(xp.mean(g1, axis=(1, 2))), dtype=np.float64)
        elif eos_tab is not None and eos_tab.gamma1 is not None:
            lr_e, le_e = eos_tab.lrho, eos_tab.le
            rho_h = np.asarray(to_numpy(rho), dtype=np.float64)
            e_h = np.asarray(to_numpy(e), dtype=np.float64)
            ixe = np.clip((np.log10(np.maximum(rho_h, 1e-300)) - lr_e[0]) / (lr_e[1] - lr_e[0]), 0.0, len(lr_e) - 1.000001)
            iye = np.clip((np.log10(np.maximum(e_h + eos_tab.e_off, 1.0)) - le_e[0]) / (le_e[1] - le_e[0]), 0.0, len(le_e) - 1.000001)
            i0e, j0e = ixe.astype(np.int64), iye.astype(np.int64)
            fxe, fye = ixe - i0e, iye - j0e
            gt = np.asarray(eos_tab.gamma1, dtype=np.float64)
            g1_all = ((1.0 - fxe) * ((1.0 - fye) * gt[i0e, j0e] + fye * gt[i0e, j0e + 1])
                      + fxe * ((1.0 - fye) * gt[i0e + 1, j0e] + fye * gt[i0e + 1, j0e + 1]))
            g1_xz = g1_all[:, :, 0]
            g1_1d = np.mean(g1_all, axis=(1, 2))
        else:
            g1_xz = np.full((nz, nx), 5.0 / 3.0, dtype=np.float64)
            g1_1d = np.full(nz, 5.0 / 3.0, dtype=np.float64)

        T_1d = np.asarray(to_numpy(xp.mean(T, axis=(1, 2))), dtype=np.float64)
        P_1d = np.asarray(to_numpy(xp.mean(P, axis=(1, 2))), dtype=np.float64)
        rho_1d = np.asarray(to_numpy(xp.mean(rho, axis=(1, 2))), dtype=np.float64)
        e_1d = np.asarray(to_numpy(xp.mean(e, axis=(1, 2))), dtype=np.float64)
        nabla = np.gradient(np.log(np.maximum(T_1d, 1.0)), np.log(np.maximum(P_1d, 1e-300)))
        if eos_tab is not None and eos_tab.s is not None:
            lr_e, le_e = eos_tab.lrho, eos_tab.le
            s_tab = np.asarray(eos_tab.s, dtype=np.float64)
            T_tab = np.asarray(eos_tab.T, dtype=np.float64)
            lP_tab = np.asarray(eos_tab.logP, dtype=np.float64)
            ixe1 = np.clip((np.log10(np.maximum(rho_1d, 1e-300)) - lr_e[0]) / (lr_e[1] - lr_e[0]), 0.0, len(lr_e) - 1.000001)
            iye1 = np.clip((np.log10(np.maximum(e_1d + eos_tab.e_off, 1.0)) - le_e[0]) / (le_e[1] - le_e[0]), 0.0, len(le_e) - 1.000001)
            i01, j01 = ixe1.astype(np.int64), iye1.astype(np.int64)
            fx1, fy1 = ixe1 - i01, iye1 - j01
            s_1d = ((1.0 - fx1) * ((1.0 - fy1) * s_tab[i01, j01] + fy1 * s_tab[i01, j01 + 1])
                    + fx1 * ((1.0 - fy1) * s_tab[i01 + 1, j01] + fy1 * s_tab[i01 + 1, j01 + 1]))
            nabla_ad = np.empty(nz, dtype=np.float64)
            ln10 = math.log(10.0)
            for k in range(nz):
                ir = int(np.clip(np.searchsorted(lr_e, math.log10(max(rho_1d[k], 1e-300))), 1, len(lr_e) - 2))
                sk = float(s_1d[k])
                s_lo, s_hi = s_tab[ir - 1], s_tab[ir + 1]
                T_lo, P_lo = float(np.interp(sk, s_lo, T_tab[ir - 1])), float(np.interp(sk, s_lo, lP_tab[ir - 1]))
                T_hi, P_hi = float(np.interp(sk, s_hi, T_tab[ir + 1])), float(np.interp(sk, s_hi, lP_tab[ir + 1]))
                dlnP = (P_hi - P_lo) * ln10
                nabla_ad[k] = (math.log(max(T_hi, 1.0) / max(T_lo, 1.0)) / dlnP
                               if abs(dlnP) > 1e-6 else (g1_1d[k] - 1.0) / max(g1_1d[k], 1.0))
        else:
            nabla_ad = (g1_1d - 1.0) / np.maximum(g1_1d, 1.0)

        up_m = vz > 0.0
        dn_m = vz < 0.0
        n_up = xp.maximum(xp.sum(up_m, axis=(1, 2)), 1)
        n_dn = xp.maximum(xp.sum(dn_m, axis=(1, 2)), 1)
        vz_up = np.asarray(to_numpy(xp.sum(xp.where(up_m, vz, 0.0), axis=(1, 2)) / n_up), dtype=np.float64) / 1e5
        vz_dn = np.asarray(to_numpy(xp.sum(xp.where(dn_m, -vz, 0.0), axis=(1, 2)) / n_dn), dtype=np.float64) / 1e5
        vz_rms = np.asarray(to_numpy(xp.sqrt(xp.mean(vz * vz, axis=(1, 2)))), dtype=np.float64) / 1e5
        cs_1d = np.sqrt(np.maximum(g1_1d * P_1d / np.maximum(rho_1d, 1e-300), 1.0)) / 1e5
        out["mlt_thermo"] = {
            "g1_xz": g1_xz.astype(np.float32),
            "z_tau1_xz": z_tau1_mm[:, 0],
            "nabla": nabla,
            "nabla_ad": nabla_ad,
            "g1_1d": g1_1d,
            "vz_up": vz_up,
            "vz_dn": vz_dn,
            "vz_rms": vz_rms,
            "cs_1d": cs_1d,
            "cs_lim": None if axis_limits is None else axis_limits.get("cs_lim"),
        }

    # 15. 3D volumetric temperature isotherm surfaces (8 temperatures, 4 per panel)
    if "isotherms_3d" in en and z is not None:
        n_uz = min(nz, 96)
        n_ux = min(nx, 96)
        n_uy = min(ny, 96)
        zu = np.linspace(float(z[0]), float(z[-1]), n_uz)
        idx_z = np.interp(zu, z, np.arange(nz))
        k0_u = np.clip(np.floor(idx_z).astype(np.int64), 0, nz - 2)
        fz_u = xp.asarray((idx_z - k0_u)[:, None, None])
        k0_d = xp.asarray(k0_u)
        ix_u = xp.asarray(np.round(np.linspace(0, nx - 1, n_ux)).astype(np.int64))
        iy_u = xp.asarray(np.round(np.linspace(0, ny - 1, n_uy)).astype(np.int64))
        ln_T = xp.log(xp.maximum(T, 500.0))
        ln_T_z = (1.0 - fz_u) * ln_T[k0_d] + fz_u * ln_T[k0_d + 1]
        ln_T_u = np.asarray(to_numpy(ln_T_z[:, ix_u, :][:, :, iy_u]), dtype=np.float32)

        iso_T = None if axis_limits is None else axis_limits.get("iso_T_levels")
        if iso_T is None or len(iso_T) < 8:
            T_levels = isotherm_levels_from_T(np.exp(ln_T_u), n=8)
        else:
            T_levels = np.asarray(iso_T, dtype=np.float64)
        zu_mm_3d = (zu / MM)[:, None, None]
        mean_z_mm = np.empty(len(T_levels), dtype=np.float64)
        for i_t, Ti in enumerate(T_levels):
            m = np.abs(ln_T_u - math.log(max(float(Ti), 1.0))) < 0.04
            if np.any(m):
                mean_z_mm[i_t] = float(np.mean(np.broadcast_to(zu_mm_3d, ln_T_u.shape)[m]))
            else:
                mean_z_mm[i_t] = float("nan")
        z0_frac = float(np.clip((0.0 - float(z[0])) / max(float(z[-1] - z[0]), 1e-30), 0.0, 1.0))
        out["isotherms_3d"] = {
            "ln_T_u": ln_T_u,
            "T_levels": T_levels,
            "mean_z_mm": mean_z_mm,
            "z0_frac": z0_frac,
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

        _title(fig, f"{title}   Optical-depth tomography", t, t_unit_s, t_unit, teff_now, teff_in, subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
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
        # heights relative to the mean: a drift of the photosphere within the box does not leave the fixed axis
        z_mean_km = float(np.mean(z_tau1_mm)) * 1000.0
        z_rel_km = _resize_smooth(z_tau1_sm * 1000.0 - z_mean_km, n_surf, sigma=0.0)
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
        z_lim = float(cube.get("relief_lim_km") or max(ptp_km, 100.0))      # the same in every frame of a run
        ax2.set_zlim(-z_lim, z_lim)
        ax2.set_xlabel("$x$ [Mm]", labelpad=6)
        ax2.set_ylabel("$y$ [Mm]", labelpad=6)
        ax2.set_zlabel(r"$z(\tau=1) - \langle z\rangle$ [km]", labelpad=9)
        for pane in (ax2.xaxis.pane, ax2.yaxis.pane, ax2.zaxis.pane):
            pane.fill = False
            pane.set_edgecolor(th["grid_c"])
        for axis in ("x", "y", "z"):
            ax2.tick_params(axis=axis, colors=th["sub_fg"], labelsize=10.2)
        ax2.set_title(r"Corrugated $\tau_\mathrm{Ross} = 1$ Surface Relief"
                      + f"\n(mean {z_mean_km:+.0f} km, peak-to-valley {ptp_km:.0f} km, colored by $T$)",
                      fontsize=12, fontweight="bold", color=th["fg"], pad=4)

        # Horizontal colorbar cleanly below ax2 (zero overlap with z-axis label)
        sm_Ts = plt.cm.ScalarMappable(cmap="afmhot", norm=norm_Ts)
        cax2 = fig.add_axes([0.615, 0.082, 0.28, 0.022])
        cb2 = fig.colorbar(sm_Ts, cax=cax2, orientation="horizontal")
        cb2.outline.set_edgecolor(th["spine_c"])
        cb2.ax.tick_params(labelsize=8.8)
        cb2.set_label(r"$T(\tau_\mathrm{Ross}=1)$ [K]", color=th["fg"], labelpad=3)

        _title(fig, f"{title}   3D cutaway & optical surface", t, t_unit_s, t_unit, teff_now, teff_in, subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def _hold_last_sample(hov: dict, t: float) -> dict:
    """Time series of the Hovmöller maps continued to the frame time t with their last sample. The samples
    (config relax_samples) can be further apart than the frames: the time axis then advanced only every 2-3 frames."""
    tt = np.asarray(hov["t"], dtype=np.float64)
    if len(tt) < 2 or not t - tt[-1] > 1e-6 * (tt[-1] - tt[0]):
        return hov
    out = {k: np.concatenate([np.asarray(v), np.asarray(v)[-1:]]) for k, v in hov.items()}
    out["t"][-1] = t
    return out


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
    n_samples = len(hov["t"])
    hov = _hold_last_sample(hov, t)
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
        im1 = _bicubic_map(ax, tt, z_mm, F_conv.T, cmap="inferno", vmin=-0.1, vmax=1.25)
        ax.plot(tt, z_tau1_mm, color=th["tau_c"], lw=1.4, label=r"mean $\tau_\mathrm{Ross}=1$ height")
        ax.axhline(0.0, color="white", ls="--", lw=0.6, alpha=0.45)
        ax.set_ylabel("Height $z$ [Mm]")
        ax.set_title(rf"Convective enthalpy flux $F_\mathrm{{enth}}(t, z) / F_\mathrm{{top}}$  ({n_samples} samples)",
                     fontsize=12, fontweight="bold", pad=4)
        ax.legend(fontsize=10, loc="upper right", framealpha=0.85)
        bx0, by0, bw, bh = ax.get_position().bounds
        c1 = fig.colorbar(im1, cax=fig.add_axes([bx0 + bw + 0.14 / 16.0, by0, 0.22 / 16.0, bh]))
        c1.outline.set_edgecolor(th["spine_c"]); c1.set_label(r"$F_\mathrm{enth} / F_\mathrm{top}$", color=th["fg"])

        # Panel 1: Flux imbalance
        ax = axes[1]
        im2 = _bicubic_map(ax, tt, z_mm, F_err.T, cmap="RdBu_r",
                           norm=TwoSlopeNorm(vmin=-0.4, vcenter=0.0, vmax=0.4))
        ax.plot(tt, z_tau1_mm, color=th["tau_c"], lw=1.2, alpha=0.85)
        ax.axhline(0.0, color="white", ls="--", lw=0.6, alpha=0.45)
        ax.set_ylabel("Height $z$ [Mm]")
        ax.set_title(r"Total flux imbalance $(F_\mathrm{rad}+F_\mathrm{enth}+F_\mathrm{kin})/F_\mathrm{top} - 1$  (waves & relaxation)",
                     fontsize=12, fontweight="bold", pad=4)
        bx0, by0, bw, bh = ax.get_position().bounds
        c2 = fig.colorbar(im2, cax=fig.add_axes([bx0 + bw + 0.14 / 16.0, by0, 0.22 / 16.0, bh]))
        c2.outline.set_edgecolor(th["spine_c"]); c2.set_label(r"$F_\mathrm{tot}/F_\mathrm{top} - 1$", color=th["fg"])

        # Panel 2: Mass-weighted horizontal mean vertical velocity <rho v_z> / <rho>
        if has_vz:
            ax = axes[2]
            vlim = _sym_limit(vz_m, 98, 0.15)
            im3 = _bicubic_map(ax, tt, z_mm, vz_m.T, cmap="coolwarm",
                               vmin=-vlim, vmax=vlim)
            ax.plot(tt, z_tau1_mm, color=th["tau_c"], lw=1.1, alpha=0.75)
            ax.axhline(0.0, color="white", ls="--", lw=0.6, alpha=0.45)
            ax.set_ylabel("Height $z$ [Mm]")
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
                a.set_xlabel(f"Time [{t_unit}]")

        _title(fig, f"{title}   Time–height wave & flux evolution", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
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
        im = _bicubic_map(ax_top, lt_grid, T_cen, H_norm, cmap="inferno",
                          norm=PowerNorm(gamma=0.45, vmin=0.005, vmax=1.0))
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
        cb.set_label("Relative ray density  (peak = 1)" if radial else "Relative column density  (peak = 1)",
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
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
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
        self.opa = opa_host.to_device(xp)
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

        # Radial samples every dx / 4 out to one cell inside the inscribed sphere; T, P, rho are interpolated to them and
        # the opacity is looked up there, as in export1d.average_global (until 2026-12-25 kappa rho itself was
        # interpolated every dx / 2: tau = 1 at 64^3 up to 4% of R1 too far out, in too cool gas)
        self.dr = 0.25 * self.dx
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
        vr = vx * self._xh + vy * self._yh + vz * self._zh

        sh_ray = (self.n_lat, self.n_lon, self.n_r)
        host = lambda a: np.asarray(to_numpy(a), dtype=np.float64).reshape(sh_ray)   # noqa: E731
        T_d, P_d, rho_d = (xp.exp(self._trilin(xp.log(a), self._ray_idx)) for a in (T, P, rho))
        T_r = host(T_d)
        vr_r = host(self._trilin(vr, self._ray_idx)) / 1e5
        kap_r = host(self._calibrated_kappa(rho_d, T_d, P_d, rho_d[None] * self.opa.kappa(xp, T_d, P_d),
                                            self.opa.planck(xp, T_d)))
        kr_r = kap_r * host(rho_d)

        # Radial optical depth integrated inward along each ray (decreasing outward with ir)
        tau = np.empty_like(kr_r)
        tau[:, :, -1] = np.maximum(kap_r[:, :, -1] * host(P_d)[:, :, -1] / self.g_top, 1e-300)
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

        _title(fig, f"{title}   Spherical tomography", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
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
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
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
    n_samples = len(hov["t"])
    hov = _hold_last_sample(hov, t)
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
        im1 = _bicubic_map(ax, tt, r_R1, L_conv.T, cmap="inferno", vmin=-0.1, vmax=1.25)
        _guides(ax, with_labels=True)
        ax.set_ylabel("Radius $r$ [$R_1$]")
        ax.set_title(rf"Convective enthalpy luminosity $L_\mathrm{{enth}}(t, r) / L_\mathrm{{1D}}$  ({n_samples} samples)",
                     fontsize=12, fontweight="bold", pad=4)
        ax.legend(fontsize=9.5, loc="upper right", ncol=3, framealpha=0.85)
        bx0, by0, bw, bh = ax.get_position().bounds
        c1 = fig.colorbar(im1, cax=fig.add_axes([bx0 + bw + 0.14 / 16.0, by0, 0.22 / 16.0, bh]))
        c1.outline.set_edgecolor(th["spine_c"]); c1.set_label(r"$L_\mathrm{enth} / L_\mathrm{1D}$", color=th["fg"])

        # Panel 1: Total luminosity imbalance
        ax = axes[1]
        im2 = _bicubic_map(ax, tt, r_R1, L_err.T, cmap="RdBu_r",
                           norm=TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=0.5))
        _guides(ax, with_labels=False)
        ax.set_ylabel("Radius $r$ [$R_1$]")
        ax.set_title(r"Total luminosity imbalance $(L_\mathrm{rad}+L_\mathrm{enth}+L_\mathrm{kin})/L_\mathrm{1D} - 1$  (waves & relaxation)",
                     fontsize=12, fontweight="bold", pad=4)
        bx0, by0, bw, bh = ax.get_position().bounds
        c2 = fig.colorbar(im2, cax=fig.add_axes([bx0 + bw + 0.14 / 16.0, by0, 0.22 / 16.0, bh]))
        c2.outline.set_edgecolor(th["spine_c"]); c2.set_label(r"$L_\mathrm{tot}/L_\mathrm{1D} - 1$", color=th["fg"])

        # Panel 2: Mass-weighted shell radial velocity <rho v_r> / <rho>
        if has_vr:
            ax = axes[2]
            vlim = _sym_limit(vr_m, 98, 0.5)
            im3 = _bicubic_map(ax, tt, r_R1, vr_m.T, cmap="coolwarm",
                               vmin=-vlim, vmax=vlim)
            _guides(ax, with_labels=False)
            ax.set_ylabel("Radius $r$ [$R_1$]")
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
                a.set_xlabel(f"Time [{t_unit}]")

        _title(fig, f"{title}   Time–radius evolution", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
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
            ax_clv.plot(mus_c, I1d, "--", color=th["vrms_c"], lw=2.0, label="1D SPHERA model (same opacity bins)")
        # straight plane-parallel rays: over the ~5 H_p above the surface a ray's mu^2 changes by 10 H_p / R in a
        # sphere, so below mu ~ sqrt(10 H_p / R) (0.2 in Arcturus, 0.05 in the Sun) the curve is not reliable
        mu_curv = clv.get("mu_curv")
        if mu_curv is not None and float(mu_curv) > float(np.min(mus_c)):
            ax_clv.axvspan(float(np.min(mus_c)), min(float(mu_curv), 1.0), color=th["sub_fg"], alpha=0.18, lw=0,
                           label="stellar curvature neglected")
        ax_clv.invert_xaxis()
        ax_clv.set_xlabel(r"Viewing angle $\mu = \cos\theta$  (center $\rightarrow$ limb)")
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
        ax_c.set_ylim(0.0, clv.get("clv_c_lim"))              # the same in every frame of a run
        ax_c.set_xlabel(r"Viewing angle $\mu = \cos\theta$  (center $\rightarrow$ limb)")
        ax_c.set_ylabel(r"RMS intensity contrast $\delta I_\mathrm{rms}$ [%]")
        ax_c.set_title("Center-to-Limb Granulation Contrast (3D corrugated limb effect)",
                       fontsize=11.8, fontweight="bold", pad=6)
        ax_c.grid(color=th["grid_c"], lw=0.6, alpha=0.6)
        for sp in ("top", "right"):
            ax_c.spines[sp].set_visible(False)
        ax_c.legend(fontsize=9.8, loc="upper right", framealpha=0.88)

        _title(fig, f"{title}   Center-to-limb darkening", t, t_unit_s, t_unit, teff_now, teff_in, subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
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
    """Movie 6: Mach number, compression -div(v), surface vorticity omega_z, and turbulent pressure support."""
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
        im = _bicubic_map(ax, x_mm, z_mm, m_xz, cmap="inferno", vmin=0.0, vmax=m_hi)
        if np.any(np.isfinite(m_xz)) and float(np.nanmax(m_xz)) >= 1.0:
            ax.contour(x_mm, z_mm, m_xz, levels=[1.0], colors=[th["tau_c"]], linewidths=1.35)
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color="white", ls="--", lw=1.1, alpha=0.85)
        ax.set_ylabel("Height $z$ [Mm]")
        ax.set_xlabel("$x$ [Mm]")
        ax.set_title(r"Mach number $\mathrm{Ma} = |\mathbf{v}|/c_s$, $y=0$  (cyan: $\mathrm{Ma}=1$; dashed: $\tau=1$)",
                     fontsize=10.8, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([6.98 / 16.0, 4.46 / 9.0, 0.17 / 16.0, 2.94 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"$\mathrm{Ma}$", color=th["fg"])

        # Top-right: compression -div(v) (y = 0): shocks, but also every downflow of a stratified atmosphere
        ax = fig.add_axes([8.62 / 16.0, 4.46 / 9.0, 5.95 / 16.0, 2.94 / 9.0])
        c_pl = comp_xz / c_scale
        clim = c_raw / c_scale
        im = _bicubic_map(ax, x_mm, z_mm, c_pl, cmap="RdBu_r", vmin=-clim, vmax=clim)
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color=th["tau_c"], ls="--", lw=1.1, alpha=0.9)
        ax.set_xlabel("$x$ [Mm]")
        ax.set_title(r"Compression $-\nabla\cdot\mathbf{v}$, $y=0$  (red = compression, blue = expansion)",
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
        ma_lim = float(shk.get("ma_lim") or 3.5)
        ax = fig.add_axes([5.72 / 16.0, 0.68 / 9.0, 4.18 / 16.0, 2.86 / 9.0])
        ax.fill_betweenx(z_mm, m_mean, m_p95, color=th["accent_c"], alpha=0.22, label="mean to 95th pct")
        ax.plot(m_mean, z_mm, color=th["accent_c"], lw=2.0, label=r"$\langle\mathrm{Ma}\rangle$")
        ax.plot(m_max, z_mm, color=th["teff_c"], ls="--", lw=1.4, label=r"$\max\,\mathrm{Ma}$")
        ax.axvline(1.0, color=th["tau_c"], ls=":", lw=1.3, label="sonic (Ma = 1)")
        ax.axhline(0.0, color="white", ls="--", lw=0.7, alpha=0.5)
        ax.set_xlim(0.0, ma_lim)
        ax.set_xlabel("Mach number"); ax.set_ylabel("Height $z$ [Mm]")
        ax.set_title("Mach Number vs. Height", fontsize=11.0, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.5, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=9.0, loc="lower right", framealpha=0.88)

        # Bottom-right: Turbulent pressure support
        pt_lim = float(shk.get("pt_lim") or 50.0)
        ax = fig.add_axes([11.05 / 16.0, 0.68 / 9.0, 4.25 / 16.0, 2.86 / 9.0])
        ax.plot(100.0 * pt_pg, z_mm, color=th["vrms_c"], lw=2.1, label=r"vertical $\langle\rho v_z^2\rangle/\langle P\rangle$")
        ax.plot(100.0 * pt_iso, z_mm, color=th["vz_c"], ls="--", lw=1.6, label=r"isotropic $\langle\rho v^2\rangle/3\langle P\rangle$")
        ax.axhline(0.0, color="white", ls="--", lw=0.7, alpha=0.5)
        ax.set_xlim(0.0, pt_lim)
        ax.set_xlabel(r"$P_\mathrm{turb} / P_\mathrm{gas}$ [%]"); ax.set_ylabel("Height $z$ [Mm]")
        ax.set_title("Turbulent Pressure Support", fontsize=11.0, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.5, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=9.0, loc="lower right", framealpha=0.88)

        _title(fig, f"{title}   Shocks, Mach & vorticity", t, t_unit_s, t_unit, teff_now, teff_in, subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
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
        # the same axes in every frame: the spectra (maximum 1) reach lower values on finer grids, ~1e-5 at 64^2 columns
        # (start-up; ~3e-4 later), ~1e-6 from 128^2 on
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(0.88 * float(k_cen[0]), 1.14 * float(k_cen[-1]))
        ax.set_ylim(10.0 ** round(-5.0 - 2.0 * math.log10(max(len(k_cen), 1) / 32.0)), 2.0)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"Horizontal wavenumber $k = 2\pi / \Lambda$ [Mm$^{-1}$]")
        ax.set_ylabel("Normalized power $P(k)$")
        ax.set_title("Photospheric Granulation & Kinetic Energy Power Spectra", fontsize=11.3, fontweight="bold", pad=6)
        ax.grid(color=th["grid_c"], which="major", lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if ax.get_legend_handles_labels()[0]:                   # (nothing to draw before the flow starts)
            ax.legend(fontsize=9.3, loc="lower left", framealpha=0.88)

        # Top-right: Scale-vs-depth spectrogram
        ax = fig.add_axes([8.62 / 16.0, 4.52 / 9.0, 6.08 / 16.0, 2.86 / 9.0])
        im = _bicubic_map(ax, lam_mm[::-1], z_mm, E_kz[:, ::-1], cmap="magma", vmin=0.0, vmax=1.0, log_x=True)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.axhline(0.0, color=th["tau_c"], ls="--", lw=1.0, alpha=0.85)
        ax.set_xlabel(r"Horizontal wavelength $\Lambda = 2\pi/k$ [Mm]")
        ax.set_ylabel("Height $z$ [Mm]")
        ax.set_title(r"Convective Scale vs. Depth  ($k\,E_k(k, z)$, normalized per layer)",
                     fontsize=11.3, fontweight="bold", pad=6)
        cb = fig.colorbar(im, cax=fig.add_axes([14.80 / 16.0, 4.52 / 9.0, 0.18 / 16.0, 2.86 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"Norm. $k E_k$", color=th["fg"])

        # Bottom-left: Upflow / downflow area filling factor vs z
        ax = fig.add_axes([0.96 / 16.0, 0.68 / 9.0, 6.40 / 16.0, 2.78 / 9.0])
        ax.fill_betweenx(z_mm, 0.0, f_up, color=th["teff_c"], alpha=0.22, label="upflow area ($v_z > 0$)")
        ax.fill_betweenx(z_mm, f_up, 100.0, color=th["vrms_c"], alpha=0.20, label="downflow area ($v_z < 0$)")
        ax.plot(f_up, z_mm, color="#FFFFFF", lw=2.0)
        ax.axvline(50.0, color=th["sub_fg"], ls=":", lw=1.0)
        ax.axhline(0.0, color=th["tau_c"], ls="--", lw=1.0, alpha=0.85)
        ax.set_xlim(15.0, 88.0)
        ax.set_xlabel("Upflow area fraction [%]"); ax.set_ylabel("Height $z$ [Mm]")
        ax.set_title("Convective Upflow / Downflow Area Filling Factor", fontsize=11.3, fontweight="bold", pad=6)
        ax.grid(color=th["grid_c"], lw=0.5, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=9.5, loc="lower right", framealpha=0.88)

        # Bottom-right: Brightness-velocity joint PDF (fixed per-run axes, aligned with top-right spectrogram)
        ax = fig.add_axes([8.62 / 16.0, 0.68 / 9.0, 6.08 / 16.0, 2.78 / 9.0])
        if "H2n" in pwr and "xe" in pwr and "ye" in pwr:
            H2n = np.asarray(pwr["H2n"], dtype=np.float64)
            xe = np.asarray(pwr["xe"], dtype=np.float64)
            ye = np.asarray(pwr["ye"], dtype=np.float64)
            q1, q2, q3, q4 = pwr["quads"]
            im = ax.pcolormesh(xe, ye, np.where(H2n > 0.0, H2n, np.nan).T, cmap="magma",
                               norm=LogNorm(vmin=0.005, vmax=1.0), shading="flat", rasterized=True)
            ax.axvline(0.0, color="#FFFFFF", ls="--", lw=1.0, alpha=0.65)
            ax.axhline(1.0, color="#FFFFFF", ls="--", lw=1.0, alpha=0.65)
            ax.text(0.97, 0.94, f"bright upflows\n{q1:.0f}%", transform=ax.transAxes,
                    color=th["tau_c"], ha="right", va="top", fontsize=8.8, fontweight="bold")
            ax.text(0.03, 0.06, f"dark lanes\n{q3:.0f}%", transform=ax.transAxes,
                    color="#58A6FF", ha="left", va="bottom", fontsize=8.8, fontweight="bold")
            ax.text(0.03, 0.94, f"bright downflows\n{q2:.0f}%", transform=ax.transAxes,
                    color=th["accent_c"], ha="left", va="top", fontsize=8.4)
            ax.text(0.97, 0.06, f"dark upflows\n{q4:.0f}%", transform=ax.transAxes,
                    color=th["sub_fg"], ha="right", va="bottom", fontsize=8.4)
            ax.set_xlim(float(xe[0]), float(xe[-1]))
            ax.set_ylim(float(ye[0]), float(ye[-1]))
            cb = fig.colorbar(im, cax=fig.add_axes([14.80 / 16.0, 0.68 / 9.0, 0.18 / 16.0, 2.78 / 9.0]))
            cb.outline.set_edgecolor(th["spine_c"]); cb.set_label("Rel. density", color=th["fg"])
        ax.set_xlabel(r"Vertical velocity $v_z$ at $\tau_\mathrm{Ross}=1$ [km s$^{-1}$]")
        ax.set_ylabel(r"$I(\mu=1) / \langle I\rangle$")
        ax.set_title("Brightness–Velocity Joint PDF (Origin of Convective Blueshift)",
                     fontsize=11.0, fontweight="bold", pad=6)

        _title(fig, f"{title}   Granulation scales & spectra", t, t_unit_s, t_unit, teff_now, teff_in, subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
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
        im = _bicubic_map(ax, x_mm, z_mm, q_xz, cmap="RdBu_r",
                          norm=SymLogNorm(linthresh=qlim * 0.02, vmin=-qlim, vmax=qlim))
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color=th["tau_c"], ls="--", lw=1.1, alpha=0.9)
        ax.set_ylabel("Height $z$ [Mm]")
        ax.set_xlabel("$x$ [Mm]")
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
        im = _bicubic_map(ax, x_mm, z_mm, s_pl, cmap="viridis", vmin=s0, vmax=s1)
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color=th["tau_c"], ls="--", lw=1.1, alpha=0.9)
        ax.set_xlabel("$x$ [Mm]")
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
        ax.set_title(r"$Q_\mathrm{rad}/\rho$ at $\tau_\mathrm{Ross}=1$" + "\n(blue = cooling, red = heating)",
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
            im = _bicubic_map(ax, x_mm, z_mm, lne, cmap="cividis", vmin=n0, vmax=n1)
            cb = fig.colorbar(im, cax=fig.add_axes([14.68 / 16.0, 0.68 / 9.0, 0.17 / 16.0, 2.86 / 9.0]))
            cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"$\log_{10}\,n_e$ [cm$^{-3}$]", color=th["fg"])
        else:
            ax.text(0.5, 0.5, "n_e unavailable (rebuild EOS table)", transform=ax.transAxes,
                    ha="center", va="center", color=th["sub_fg"])
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color=th["tau_c"], ls="--", lw=1.2, alpha=0.95)
        ax.set_xlim(float(x_mm[0]), float(x_mm[-1]))
        ax.set_ylim(float(z_mm[0]), float(z_mm[-1]))
        ax.set_xlabel("$x$ [Mm]"); ax.set_ylabel("Height $z$ [Mm]")
        ax.set_title(r"Electron number density $\log_{10}\,n_e$, $y=0$  (H-ionization front beneath $\tau_\mathrm{Ross}=1$)",
                     fontsize=11.0, fontweight="bold", pad=5)

        _title(fig, f"{title}   Radiative engine & ionization", t, t_unit_s, t_unit, teff_now, teff_in, subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_convection_budget_frame(
    path: str,
    t: float,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    z_mm: np.ndarray,
    conv: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 9: Enthalpy flux, buoyancy work, subsurface kinetic-energy flux map & vertical flux budget."""
    th = _DARK_THEME
    fe_xz = np.asarray(conv["fe_xz"], dtype=np.float64)
    wb_xz = np.asarray(conv["wb_xz"], dtype=np.float64)
    fkin_map = np.asarray(conv["fkin_map"], dtype=np.float64)
    z_sub_mm = float(conv["z_sub_mm"])
    z_tau1_xz = np.asarray(conv["z_tau1_xz"], dtype=np.float64)
    F_enth = np.asarray(conv["F_enth"], dtype=np.float64)
    F_kin = np.asarray(conv["F_kin"], dtype=np.float64)
    F_rad = np.asarray(conv["F_rad"], dtype=np.float64)
    F_tot = F_enth + F_kin + F_rad

    wlim = _sym_limit(wb_xz, 99.0, 1e-4)
    w_exp = int(math.floor(math.log10(wlim)))
    w_sc = 10.0 ** w_exp

    with plt.rc_context(_rc_theme(dark=True, font_size=11.5)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])

        # Top-left: Enthalpy flux (y = 0)
        ax = fig.add_axes([0.92 / 16.0, 4.48 / 9.0, 5.85 / 16.0, 2.90 / 9.0])
        flim = _sym_limit(fe_xz, 99.0, 1.0)
        im = _bicubic_map(ax, x_mm, z_mm, fe_xz, cmap="RdBu_r",
                          norm=SymLogNorm(linthresh=0.15, vmin=-flim, vmax=flim))
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color=th["tau_c"], ls="--", lw=1.25, alpha=0.95)
        ax.set_ylabel("Height $z$ [Mm]")
        ax.set_xlabel("$x$ [Mm]")
        ax.set_title(r"Enthalpy Flux $\rho v_z (h - \langle h\rangle)/F_*$, $y=0$  (blue above $\tau=1$: overshoot)",
                     fontsize=10.3, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([6.87 / 16.0, 4.48 / 9.0, 0.17 / 16.0, 2.90 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"$F_\mathrm{enth}/F_*$", color=th["fg"])

        # Top-right: Buoyancy work (y = 0)
        ax = fig.add_axes([8.55 / 16.0, 4.48 / 9.0, 5.85 / 16.0, 2.90 / 9.0])
        im = _bicubic_map(ax, x_mm, z_mm, wb_xz / w_sc, cmap="PuOr_r",
                          norm=SymLogNorm(linthresh=0.04 * (wlim / w_sc), vmin=-(wlim / w_sc), vmax=(wlim / w_sc)))
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color=th["tau_c"], ls="--", lw=1.25, alpha=0.95)
        ax.set_xlabel("$x$ [Mm]")
        ax.set_title(r"Buoyancy Work $-g\,v_z(\rho - \langle\rho\rangle)$, $y=0$  (orange: driving, purple: braking)",
                     fontsize=10.3, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([14.50 / 16.0, 4.48 / 9.0, 0.17 / 16.0, 2.90 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"])
        cb.set_label(rf"$W_b$ [$10^{{{w_exp}}}$ erg cm$^{{-3}}$ s$^{{-1}}$]", color=th["fg"])

        # Bottom-left: Subsurface kinetic-energy flux map
        ax = fig.add_axes([0.92 / 16.0, 0.68 / 9.0, 3.05 / 16.0, 2.86 / 9.0])
        klim = _sym_limit(fkin_map, 99.0, 0.2)
        im = ax.imshow(fkin_map.T, origin="lower", extent=[float(x_mm[0]), float(x_mm[-1]), float(y_mm[0]), float(y_mm[-1])],
                       cmap="RdBu_r", norm=SymLogNorm(linthresh=0.1, vmin=-klim, vmax=klim), interpolation="bicubic")
        ax.set_xlabel("$x$ [Mm]"); ax.set_ylabel("$y$ [Mm]")
        ax.set_title(rf"Kinetic Energy Flux at $z={z_sub_mm:.3g}$ Mm" + "\n(blue = plunging downdraft cores)",
                     fontsize=10.2, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([4.08 / 16.0, 0.68 / 9.0, 0.16 / 16.0, 2.86 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"$F_\mathrm{kin}/F_*$", color=th["fg"])

        # Bottom-right: Vertical energy-flux budget (fixed y-axis across frames)
        ax = fig.add_axes([6.10 / 16.0, 0.68 / 9.0, 9.20 / 16.0, 2.86 / 9.0])
        ax.plot(z_mm, F_enth, color=th["accent_c"], lw=2.3, label=r"enthalpy $F_\mathrm{enth}/F_*$")
        ax.plot(z_mm, F_kin, color=th["vrms_c"], lw=2.0, label=r"kinetic $F_\mathrm{kin}/F_*$")
        if np.any(np.isfinite(F_rad)):
            ax.plot(z_mm, F_rad, color=th["tau_c"], lw=2.2, label=r"radiative $F_\mathrm{rad}/F_*$")
            ax.plot(z_mm, F_tot, color="#FFFFFF", lw=2.0, ls="--", label=r"total $F_\mathrm{tot}/F_*$")
        ax.fill_between(z_mm, 0.0, F_enth, where=(F_enth < 0.0) & (z_mm > 0.2 * float(z_mm[0])),
                        color=th["vrms_c"], alpha=0.22, label=r"overshoot ($F_\mathrm{enth} < 0$)")
        ax.axhline(0.0, color=th["sub_fg"], lw=0.8, alpha=0.6)
        ax.axhline(1.0, color="#FFFFFF", ls=":", lw=1.0, alpha=0.55)
        ax.axvline(0.0, color=th["tau_c"], ls="--", lw=1.0, alpha=0.75)
        ax.set_xlim(float(z_mm[0]), float(z_mm[-1]))
        ax.set_ylim(float(conv.get("flux_lo") or -0.8), float(conv.get("flux_hi") or 2.0))
        ax.set_xlabel("Height $z$ [Mm]"); ax.set_ylabel(r"Normalized flux $F / (\sigma T_\mathrm{eff,in}^4)$")
        ax.set_title("Horizontally Averaged Vertical Energy-Flux Budget & Overshoot Layer",
                     fontsize=11.0, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8.6, ncol=3, loc="upper right", framealpha=0.88)

        _title(fig, f"{title}   Convective energy transport & buoyancy", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_spectral_line_frame(
    path: str,
    t: float,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    spec: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 10: Synthetic 3D LTE spectral line profiles, C-shape bisectors, Dopplergram & granule/lane split."""
    th = _DARK_THEME
    v_grid = np.asarray(spec["v_grid"], dtype=np.float64)
    prof_w = np.asarray(spec["prof_weak"], dtype=np.float64)
    prof_s = np.asarray(spec["prof_strong"], dtype=np.float64)
    prof_1d = np.asarray(spec["prof_1d"], dtype=np.float64)
    vb_w = np.asarray(spec["vb_weak"], dtype=np.float64)
    fb_w = np.asarray(spec["fb_weak"], dtype=np.float64)
    vb_s = np.asarray(spec["vb_strong"], dtype=np.float64)
    fb_s = np.asarray(spec["fb_strong"], dtype=np.float64)
    v_dopp = np.asarray(spec["v_dopp"], dtype=np.float64)
    prof_gran = np.asarray(spec["prof_gran"], dtype=np.float64)
    prof_lane = np.asarray(spec["prof_lane"], dtype=np.float64)
    v_lim = float(spec.get("v_lim") or float(np.max(np.abs(v_grid))))
    bis_lo = float(spec.get("bis_lo") if spec.get("bis_lo") is not None else -2.5)
    bis_hi = float(spec.get("bis_hi") if spec.get("bis_hi") is not None else 1.5)

    with plt.rc_context(_rc_theme(dark=True, font_size=11.5)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])

        # Top-left: 3D vs 1D line profile (compact legend strictly in clear lower-right wing region)
        ax = fig.add_axes([0.96 / 16.0, 4.52 / 9.0, 6.40 / 16.0, 2.86 / 9.0])
        ax.plot(v_grid, prof_s, color=th["tau_c"], lw=2.3, label="3D strong Fe I")
        ax.plot(v_grid, prof_1d, color="#FFFFFF", ls="--", lw=1.7, alpha=0.85, label="1D static avg")
        ax.plot(v_grid, prof_w, color=th["accent_c"], lw=2.0, label="3D weak Fe I")
        ax.axvline(0.0, color=th["sub_fg"], ls=":", lw=1.0)
        ax.set_xlim(-v_lim, v_lim); ax.set_ylim(0.04, 1.06)
        ax.set_xlabel(r"Doppler velocity $\Delta v$ [km s$^{-1}$]  ($<0$ blueshift, $>0$ redshift)")
        ax.set_ylabel(r"Normalized intensity $I / I_c$")
        ax.set_title("Disk-Center Synthetic Spectral Line Profiles (3D vs. 1D Static)", fontsize=11.0, fontweight="bold", pad=6)
        ax.grid(color=th["grid_c"], lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8.8, loc="lower right", framealpha=0.90)

        # Top-right: C-shape bisectors (fixed x-axis across frames)
        ax = fig.add_axes([8.62 / 16.0, 4.52 / 9.0, 6.45 / 16.0, 2.86 / 9.0])
        if len(vb_s):
            ax.plot(vb_s, fb_s, "o-", color=th["tau_c"], lw=2.3, ms=3.8, label="strong line bisector")
        if len(vb_w):
            ax.plot(vb_w, fb_w, "s-", color=th["accent_c"], lw=2.1, ms=3.6, label="weak line bisector")
        ax.axvline(0.0, color="#FFFFFF", ls="--", lw=1.1, alpha=0.7, label="rest wavelength ($v=0$)")
        ax.set_xlim(bis_lo, bis_hi); ax.set_ylim(0.18, 0.98)
        ax.set_xlabel(r"Bisector velocity [km s$^{-1}$]  ($<0$ convective blueshift)")
        ax.set_ylabel(r"Normalized intensity $I / I_c$")
        ax.set_title("Line Bisectors: 3D Convective Blueshift & C-Shape Asymmetry", fontsize=11.0, fontweight="bold", pad=6)
        ax.grid(color=th["grid_c"], lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=9.0, loc="lower left", framealpha=0.90)

        # Bottom-left: Spatially resolved line-core Dopplergram
        ax = fig.add_axes([0.96 / 16.0, 0.68 / 9.0, 3.05 / 16.0, 2.82 / 9.0])
        dlim = _sym_limit(v_dopp, 98.5, float(spec.get("dopp_min", 2.5)))
        im = ax.imshow(v_dopp.T, origin="lower", extent=[float(x_mm[0]), float(x_mm[-1]), float(y_mm[0]), float(y_mm[-1])],
                       cmap="RdBu_r", vmin=-dlim, vmax=dlim, interpolation="bicubic")
        ax.set_xlabel("$x$ [Mm]"); ax.set_ylabel("$y$ [Mm]")
        ax.set_title("Synthetic Line-Core Dopplergram\n(blue = rising granules, red = lanes)",
                     fontsize=10.3, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([4.12 / 16.0, 0.68 / 9.0, 0.16 / 16.0, 2.82 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"$v_\mathrm{core}$ [km s$^{-1}$]", color=th["fg"])

        # Bottom-right: Granule vs Lane profiles (compact legend strictly in clear lower-right wing region)
        ax = fig.add_axes([5.65 / 16.0, 0.68 / 9.0, 9.42 / 16.0, 2.82 / 9.0])
        ax.plot(v_grid, prof_gran, color="#58A6FF", lw=2.2, label="brightest 15% granules")
        ax.plot(v_grid, prof_lane, color="#F85149", lw=2.2, label="darkest 15% lanes")
        ax.plot(v_grid, prof_s, color="#FFFFFF", lw=2.0, ls="--", label="3D disk-center avg")
        ax.axvline(0.0, color=th["sub_fg"], ls=":", lw=1.0)
        ax.set_xlim(-v_lim, v_lim); ax.set_ylim(0.04, 1.06)
        ax.set_xlabel(r"Doppler velocity $\Delta v$ [km s$^{-1}$]")
        ax.set_ylabel(r"Normalized intensity $I / I_c$")
        ax.set_title("Origin of Line Asymmetry: Granule Cores vs. Intergranular Lanes", fontsize=11.0, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8.8, loc="lower right", framealpha=0.90)

        _title(fig, f"{title}   Synthetic 3D spectral line & bisector", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_plume_3d_frame(
    path: str,
    t: float,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    z_mm: np.ndarray,
    plm: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 11: 3D volumetric ray-cast subsurface convection plumes + 3D vortex tubes & supersonic shocks."""
    th = _DARK_THEME
    ds_u = np.asarray(plm["ds_u"], dtype=np.float32)
    vz_u = np.asarray(plm["vz_u"], dtype=np.float32)
    om_u = np.asarray(plm["om_u"], dtype=np.float32)
    ma_u = np.asarray(plm["ma_u"], dtype=np.float32)
    z0_frac = float(plm["z0_frac"])

    img_plume, proj_fn, half_b = _raycast_volume_fast(ds_u, vz_u, "plumes", z0_frac)
    img_vort, _, _ = _raycast_volume_fast(om_u, ma_u, "vort_shock", z0_frac)
    hx, hy, hz_b = half_b
    z0_b = -hz_b + z0_frac * (2.0 * hz_b)
    z0_ring = np.array([[-hx, -hy, z0_b], [hx, -hy, z0_b], [hx, hy, z0_b], [-hx, hy, z0_b], [-hx, -hy, z0_b]])

    with plt.rc_context(_rc_theme(dark=True, font_size=11.5)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])
        panels = [
            (img_plume,
             r"3D Subsurface Convection Plumes  (cyan: cold downdrafts, amber: warm upflows)",
             [("#38BDF8", r"Cold low-entropy downdrafts ($s < \langle s\rangle - 0.9\sigma_s,\; v_z < 0$)"),
              ("#F59E0B", r"Warm high-entropy upflow cores ($s > \langle s\rangle + 0.7\sigma_s,\; v_z > 0$)"),
              ("#56D4DD", r"Dashed ring: photosphere level $z = 0$ ($\tau_\mathrm{Ross} \approx 1$)")]),
            (img_vort,
             r"3D Vortex Tubes & Supersonic Shocks  (violet-gold: $|\boldsymbol{\omega}|$, red-orange: $\mathrm{Ma}>1.1$)",
             [("#C084FC", r"High-enstrophy 3D vortex tubes ($|\boldsymbol{\omega}| > 1.6\,P_{90}$)"),
              ("#FB7185", r"Supersonic shock pockets ($\mathrm{Ma} > 1.15$, chromosphere/lanes)"),
              ("#56D4DD", r"Dashed ring: photosphere level $z = 0$ ($\tau_\mathrm{Ross} \approx 1$)")]),
        ]
        for idx_p, (img_v, ptitle, leg_items) in enumerate(panels):
            x0_ax = 0.22 / 16.0 if idx_p == 0 else 7.95 / 16.0
            ax = fig.add_axes([x0_ax, 1.55 / 9.0, 7.30 / 16.0, 5.90 / 9.0], facecolor=th["bg"])
            ax.imshow(img_v, origin="lower", interpolation="bicubic")
            _draw_raycast_3d_axes(ax, proj_fn, half_b, x_mm, y_mm, z_mm, th)
            px0, py0 = proj_fn(z0_ring)
            ax.plot(px0, py0, color=th["tau_c"], ls="--", lw=1.25, alpha=0.80)
            ax.set_axis_off()
            ax.set_title(ptitle, fontsize=10.6, fontweight="bold", color=th["fg"], pad=6)
            for li, (col_l, txt_l) in enumerate(leg_items):
                ax.text(0.04, -0.105 - 0.052 * li, "■  " + txt_l, transform=ax.transAxes,
                        color=col_l, fontsize=9.1, va="top", ha="left")

        _title(fig, f"{title}   3D volumetric plumes, vortices & shocks", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_isotherms_3d_frame(
    path: str,
    t: float,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    z_mm: np.ndarray,
    iso: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 16 (box-in-a-star): 3D volumetric shaded isotherm surfaces (8 temperatures, 4 per panel)."""
    from scipy.ndimage import gaussian_filter

    th = _DARK_THEME
    ln_T_u = np.asarray(iso["ln_T_u"], dtype=np.float32)
    T_levels = np.asarray(iso["T_levels"], dtype=np.float64)
    mean_z_mm = np.asarray(iso["mean_z_mm"], dtype=np.float64)
    z0_frac = float(iso["z0_frac"])

    # Light visual-only smoothing so surface normals are smooth without voxel stair-stepping
    ln_T_sm = gaussian_filter(ln_T_u, sigma=0.75, mode=("nearest", "wrap", "wrap")).astype(np.float32)

    cols_left_hex = ("#60A5FA", "#2DD4BF", "#A3E635", "#FBBF24")
    cols_right_hex = ("#FDE047", "#FB923C", "#F43F5E", "#C084FC")
    cols_left = np.stack([_hex_to_rgb_f32(c) for c in cols_left_hex], axis=0)
    cols_right = np.stack([_hex_to_rgb_f32(c) for c in cols_right_hex], axis=0)
    alphas_left = np.array([0.26, 0.34, 0.44, 0.64], dtype=np.float32)
    alphas_right = np.array([0.28, 0.38, 0.50, 0.68], dtype=np.float32)

    img_left, proj_fn, half_b = _raycast_isotherms_fast(
        ln_T_sm, np.log(np.maximum(T_levels[:4], 1.0)), cols_left, alphas_left
    )
    img_right, _, _ = _raycast_isotherms_fast(
        ln_T_sm, np.log(np.maximum(T_levels[4:8], 1.0)), cols_right, alphas_right
    )
    hx, hy, hz_b = half_b
    z0_b = -hz_b + z0_frac * (2.0 * hz_b)
    z0_ring = np.array([[-hx, -hy, z0_b], [hx, -hy, z0_b], [hx, hy, z0_b], [-hx, hy, z0_b], [-hx, -hy, z0_b]])

    with plt.rc_context(_rc_theme(dark=True, font_size=11.5)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])
        panels = [
            (img_left,
             "3D Isotherm Surfaces: Upper Atmosphere & Photosphere",
             list(zip(cols_left_hex, T_levels[:4], mean_z_mm[:4]))),
            (img_right,
             "3D Isotherm Surfaces: Sub-Photosphere & Deep Convection",
             list(zip(cols_right_hex, T_levels[4:8], mean_z_mm[4:8]))),
        ]
        for idx_p, (img_v, ptitle, items) in enumerate(panels):
            x0_ax = 0.22 / 16.0 if idx_p == 0 else 7.95 / 16.0
            ax = fig.add_axes([x0_ax, 1.55 / 9.0, 7.30 / 16.0, 5.90 / 9.0], facecolor=th["bg"])
            ax.imshow(img_v, origin="lower", interpolation="bilinear")
            _draw_raycast_3d_axes(ax, proj_fn, half_b, x_mm, y_mm, z_mm, th)
            px0, py0 = proj_fn(z0_ring)
            ax.plot(px0, py0, color=th["tau_c"], ls="--", lw=1.25, alpha=0.80)
            ax.set_axis_off()
            ax.set_title(ptitle, fontsize=10.8, fontweight="bold", color=th["fg"], pad=6)

            for li, (col_l, Ti, zm) in enumerate(items):
                col_idx = li % 2
                row_idx = li // 2
                lx = 0.04 + 0.48 * col_idx
                ly = -0.105 - 0.052 * row_idx
                if math.isfinite(zm):
                    zm_num = f"{zm:+.0f}" if abs(zm) >= 10.0 else f"{zm:+.2f}"
                    z_txt = rf"($\langle z\rangle = {zm_num}$ Mm)"
                else:
                    z_txt = r"(not present)"
                ax.text(lx, ly, rf"■  $T = {Ti:.0f}$ K  {z_txt}",
                        transform=ax.transAxes, color=col_l, fontsize=9.2, va="top", ha="left")
            ax.text(0.04, -0.209,
                    r"---  Dashed ring: photosphere level $z = 0$ ($\tau_\mathrm{Ross} \approx 1$)",
                    transform=ax.transAxes, color=th["tau_c"], fontsize=8.9, va="top", ha="left")

        _title(fig, f"{title}   3D Isotherm Surfaces", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_waves_stability_frame(
    path: str,
    t: float,
    x_mm: np.ndarray,
    z_mm: np.ndarray,
    wav: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 12: Acoustic pressure perturbations, reverse granulation, correlation flip & Brunt-Vaisala stability."""
    th = _DARK_THEME
    dp_xz = np.asarray(wav["dp_xz"], dtype=np.float64)
    dt_xz = np.asarray(wav["dt_xz"], dtype=np.float64)
    z_tau1_xz = np.asarray(wav["z_tau1_xz"], dtype=np.float64)
    r_Tvz = np.asarray(wav["r_Tvz"], dtype=np.float64)
    r_TT1 = np.asarray(wav["r_TT1"], dtype=np.float64)
    nu_BV_hz = np.asarray(wav["nu_BV_hz"], dtype=np.float64)
    nu_ac_hz = np.asarray(wav["nu_ac_hz"], dtype=np.float64)

    nu_scale = float(wav.get("nu_scale") or (1.0e3 if float(np.nanmax(nu_ac_hz)) >= 5.0e-4 else 1.0e6))
    nu_unit = str(wav.get("nu_unit") or ("mHz" if nu_scale < 1.0e5 else r"\mu\mathrm{Hz}"))
    nu_BV = nu_BV_hz * nu_scale
    nu_ac = nu_ac_hz * nu_scale
    nu_lim = float(wav.get("nu_lim") or max(2.0 * math.ceil(float(np.nanpercentile(np.abs(nu_ac), 98.0)) * 1.4 / 2.0), 4.0))

    with plt.rc_context(_rc_theme(dark=True, font_size=11.5)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])

        # Top-left: Relative pressure fluctuations dP / <P>
        ax = fig.add_axes([0.92 / 16.0, 4.48 / 9.0, 5.85 / 16.0, 2.90 / 9.0])
        dplim = _sym_limit(dp_xz, 98.5, 0.5)
        im = _bicubic_map(ax, x_mm, z_mm, dp_xz, cmap="RdBu_r", vmin=-dplim, vmax=dplim)
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color=th["tau_c"], ls="--", lw=1.25, alpha=0.95)
        ax.set_ylabel("Height $z$ [Mm]")
        ax.set_xlabel("$x$ [Mm]")
        ax.set_title(r"Pressure Perturbations $\delta P / \langle P\rangle$, $y=0$  (acoustic waves & ram cushions)",
                     fontsize=10.3, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([6.87 / 16.0, 4.48 / 9.0, 0.17 / 16.0, 2.90 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"$\delta P / \langle P\rangle$ [%]", color=th["fg"])

        # Top-right: Temperature contrast dT / <T>
        ax = fig.add_axes([8.55 / 16.0, 4.48 / 9.0, 5.85 / 16.0, 2.90 / 9.0])
        dtlim = _sym_limit(dt_xz, 98.5, 0.5)
        im = _bicubic_map(ax, x_mm, z_mm, dt_xz, cmap="RdBu_r", vmin=-dtlim, vmax=dtlim)
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color=th["tau_c"], ls="--", lw=1.25, alpha=0.95)
        ax.set_xlabel("$x$ [Mm]")
        ax.set_title(r"Temperature Contrast $\delta T / \langle T\rangle$, $y=0$  (reverse granulation above $\tau=1$)",
                     fontsize=10.3, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([14.50 / 16.0, 4.48 / 9.0, 0.17 / 16.0, 2.90 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"$\delta T / \langle T\rangle$ [%]", color=th["fg"])

        # Bottom-left: Reverse-granulation correlation vs z (fixed [-1, 1] x-axis)
        ax = fig.add_axes([0.92 / 16.0, 0.68 / 9.0, 6.45 / 16.0, 2.86 / 9.0])
        ax.plot(r_Tvz, z_mm, color=th["accent_c"], lw=2.3, label=r"$r(T(z),\; v_z(z))$  (upflow-temperature link)")
        ax.plot(r_TT1, z_mm, color=th["tau_c"], lw=2.2, label=r"$r(T(z),\; T(\tau=1))$  (granule memory)")
        ax.axvline(0.0, color="#FFFFFF", ls="--", lw=1.0, alpha=0.65)
        ax.axhline(0.0, color=th["tau_c"], ls=":", lw=1.0, alpha=0.8)
        ax.fill_betweenx(z_mm, r_TT1, 0.0, where=(r_TT1 < 0.0) & (z_mm > 0.0),
                         color="#58A6FF", alpha=0.22, label="reverse granulation ($r < 0$)")
        ax.set_xlim(-1.0, 1.0)
        ax.set_xlabel("Pearson correlation coefficient $r$"); ax.set_ylabel("Height $z$ [Mm]")
        ax.set_title("Granulation Inversion & Convective Overshoot Signature", fontsize=11.0, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8.9, loc="lower left", framealpha=0.88)

        # Bottom-right: Brunt-Vaisala & acoustic cutoff vs z (fixed per-run frequency x-axis)
        ax = fig.add_axes([8.55 / 16.0, 0.68 / 9.0, 6.55 / 16.0, 2.86 / 9.0])
        ax.plot(nu_BV, z_mm, color=th["vrms_c"], lw=2.3,
                label=r"Brunt–Väisälä $\mathrm{sgn}(N^2)|N|/(2\pi)$")
        ax.plot(nu_ac, z_mm, color=th["accent_c"], lw=2.2, ls="--",
                label=r"acoustic cutoff $\nu_\mathrm{ac} = c_s / (4\pi H_p)$")
        ax.fill_betweenx(z_mm, nu_BV, 0.0, where=nu_BV < 0.0,
                         color="#F85149", alpha=0.20, label=r"convectively unstable ($N^2 < 0$)")
        ax.fill_betweenx(z_mm, 0.0, nu_BV, where=nu_BV > 0.0,
                         color="#56D4DD", alpha=0.18, label=r"gravity-wave cavity ($N^2 > 0$)")
        ax.axvline(0.0, color="#FFFFFF", ls="-", lw=0.9, alpha=0.55)
        ax.axhline(0.0, color=th["tau_c"], ls=":", lw=1.0, alpha=0.8)
        ax.set_xlim(-nu_lim, nu_lim)
        ax.set_xlabel(rf"Characteristic frequency $\nu$ [${nu_unit}$]"); ax.set_ylabel("Height $z$ [Mm]")
        ax.set_title("Asteroseismic Propagation Cavities & Convective Stability", fontsize=11.0, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8.7, loc="lower right", framealpha=0.88)

        _title(fig, f"{title}   Acoustic waves, reverse granulation & stability", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_granule_census_frame(
    path: str,
    t: float,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    gran: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 13 (box-in-a-star): Granule segmentation, horizontal divergence, diameter census & size-brightness scaling."""
    th = _DARK_THEME
    I_rel = np.asarray(gran["I_rel"], dtype=np.float64)
    bnd = np.asarray(gran["bnd"], dtype=bool)
    div_h = np.asarray(gran["div_h"], dtype=np.float64)
    vx_t1 = np.asarray(gran["vx_t1"], dtype=np.float64)
    vy_t1 = np.asarray(gran["vy_t1"], dtype=np.float64)
    diams = np.asarray(gran["diams"], dtype=np.float64)
    mean_I = np.asarray(gran["mean_I"], dtype=np.float64)
    mean_vz = np.asarray(gran["mean_vz"], dtype=np.float64)
    hp_mm = float(gran.get("Hp_mm", (float(x_mm[-1] - x_mm[0])) / 40.0))
    d_lim = float(gran.get("gran_d_lim") or (20.0 * hp_mm))
    vz_lim = float(gran.get("vz_lim") or 10.0)
    v_sc_lim = 0.4 * vz_lim if gran.get("slow") else max(0.25 * vz_lim, 2.5)
    c_f = float(gran.get("contrast_f", 1.0))

    d_raw = _sym_limit(div_h, 98.5, 1e-8)
    d_exp = int(math.floor(math.log10(d_raw)))
    d_sc = 10.0 ** d_exp
    nx_g, ny_g = I_rel.shape
    ext_xy = [float(x_mm[0]), float(x_mm[-1]), float(y_mm[0]), float(y_mm[-1])]

    with plt.rc_context(_rc_theme(dark=True, font_size=11.5)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])

        # Top-left: Square segmented granules map on I(mu=1) (exact 1:1 aspect)
        ax = fig.add_axes([0.88 / 16.0, 4.54 / 9.0, 2.86 / 16.0, 2.86 / 9.0])
        iv0, iv1 = np.percentile(I_rel, [1.0, 99.3])
        if iv1 <= iv0:
            iv0, iv1 = 0.8, 1.2
        ax.imshow(I_rel.T, origin="lower", extent=ext_xy, cmap="afmhot",
                  vmin=iv0, vmax=iv1, interpolation="bicubic", aspect="equal")
        ov = np.zeros((ny_g, nx_g, 4), dtype=np.float32)
        ov[bnd.T, 0] = 0.0; ov[bnd.T, 1] = 0.96; ov[bnd.T, 2] = 0.83; ov[bnd.T, 3] = 0.85
        ax.imshow(ov, origin="lower", extent=ext_xy, aspect="equal")
        ax.set_ylabel("$y$ [Mm]")
        med_d = float(np.median(diams)) if len(diams) else 0.0
        d_fmt = f"{med_d:.0f}" if hp_mm >= 10.0 else f"{med_d:.2f}"
        ax.set_xlabel("$x$ [Mm]")
        ax.set_title(rf"Granule Segmentation on $I(\mu=1)$" + "\n"
                     + rf"($N={len(diams)}$ cells, median $D={d_fmt}$ Mm)",
                     fontsize=10.0, fontweight="bold", pad=5)

        # Bottom-left: Square horizontal velocity divergence + quivers on tau = 1 (exact 1:1 aspect)
        ax = fig.add_axes([0.88 / 16.0, 0.66 / 9.0, 2.86 / 16.0, 2.86 / 9.0])
        dlim = d_raw / d_sc
        im = ax.imshow((div_h / d_sc).T, origin="lower", extent=ext_xy, cmap="RdBu_r",
                       vmin=-dlim, vmax=dlim, interpolation="bicubic", aspect="equal")
        step_q = max(nx_g // 14, 1)
        qx, qy = np.meshgrid(x_mm[::step_q], y_mm[::step_q], indexing="ij")
        ax.quiver(qx, qy, vx_t1[::step_q, ::step_q], vy_t1[::step_q, ::step_q],
                  color="#FFFFFF", alpha=0.68, width=0.0032, headwidth=3.6)
        ax.set_xlabel("$x$ [Mm]"); ax.set_ylabel("$y$ [Mm]")
        ax.set_title(r"Horizontal Divergence $\nabla_h\cdot\mathbf{v}_h$ ($\tau=1$)" + "\n"
                     + "(red: expanding tops, blue: sinks)",
                     fontsize=10.0, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([3.84 / 16.0, 0.66 / 9.0, 0.16 / 16.0, 2.86 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"])
        cb.set_label(rf"$\nabla_h\cdot\mathbf{{v}}_h$ [$10^{{{d_exp}}}$ s$^{{-1}}$]", color=th["fg"])

        # Top-right: Granule diameter PDF vs 10 H_p (fixed per-run x-axis)
        ax = fig.add_axes([5.75 / 16.0, 4.54 / 9.0, 9.40 / 16.0, 2.86 / 9.0])
        bins_d = np.linspace(0.0, d_lim, 17)
        if len(diams):
            mn_d = float(np.mean(diams))
            mn_fmt = f"{mn_d:.0f}" if hp_mm >= 10.0 else f"{mn_d:.2f}"
            ax.hist(diams, bins=bins_d, color=th["accent_c"], alpha=0.65, edgecolor=th["bg"], lw=0.7,
                    label=rf"detected cells (mean {mn_fmt}, median {d_fmt} Mm)")
        hp10 = 10.0 * hp_mm
        hp_fmt = f"{hp10:.0f}" if hp_mm >= 10.0 else f"{hp10:.2f}"
        ax.axvline(hp10, color=th["tau_c"], ls="--", lw=1.8,
                   label=rf"Freytag scaling $10\,H_p \approx {hp_fmt}$ Mm")
        ax.set_xlim(0.0, d_lim)
        ax.set_xlabel(r"Equivalent granule diameter $D = 2\sqrt{A/\pi}$ [Mm]")
        ax.set_ylim(0.0, 8.0); ax.set_yticks(range(9))         # the same in every frame
        ax.set_ylabel("Number of granules")
        ax.set_title("Granule Size Distribution vs. Pressure Scale Height", fontsize=11.0, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=9.2, loc="upper right", framealpha=0.90)

        # Bottom-right: Granule diameter vs mean intensity, colored by mean vz (fixed axes)
        ax = fig.add_axes([5.75 / 16.0, 0.66 / 9.0, 8.55 / 16.0, 2.86 / 9.0])
        sc = ax.scatter(diams, mean_I, c=mean_vz, cmap="RdBu_r", vmin=-v_sc_lim, vmax=v_sc_lim,
                        s=52, edgecolor="#FFFFFF", linewidth=0.45, alpha=0.92)
        ax.axhline(1.0, color="#FFFFFF", ls=":", lw=1.0, alpha=0.55)
        ax.axvline(hp10, color=th["tau_c"], ls="--", lw=1.2, alpha=0.7)
        ax.set_xlim(0.0, d_lim)
        ax.set_ylim(1.0 - 0.15 * c_f, 1.0 + 0.35 * c_f)
        ax.set_xlabel("Equivalent granule diameter $D$ [Mm]")
        ax.set_ylabel(r"Mean granule intensity $\langle I\rangle_\mathrm{cell} / \langle I\rangle$")
        ax.set_title(r"Granule Size–Brightness–Upflow Scaling (colored by $\langle v_z\rangle$)",
                     fontsize=10.8, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        cb = fig.colorbar(sc, cax=fig.add_axes([14.42 / 16.0, 0.66 / 9.0, 0.17 / 16.0, 2.86 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"$\langle v_z\rangle$ [km s$^{-1}$]", color=th["fg"])

        _title(fig, f"{title}   Granule morphology & horizontal divergence", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_multi_wavelength_frame(
    path: str,
    t: float,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    z_mm: np.ndarray,
    mwl: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 14 (box-in-a-star): Square UV (350 nm), CIE 1931 RGB, H-band (1.64 um) & CO band (4.65 um) maps + contrast & C_I(z)."""
    th = _DARK_THEME
    I_uv = np.asarray(mwl["I_uv"], dtype=np.float64)
    rgb_srgb = np.asarray(mwl["rgb_srgb"], dtype=np.float32)
    I_h = np.asarray(mwl["I_h"], dtype=np.float64)
    I_co = np.asarray(mwl["I_co"], dtype=np.float64)
    lams = np.asarray(mwl["lams_nm"], dtype=np.float64)
    rms_c = np.asarray(mwl["rms_contrast"], dtype=np.float64)
    cf_curves = mwl["cf_curves"]
    hp_mm = float(mwl.get("Hp_mm", float(z_mm[-1] - z_mm[0]) / 20.0))
    c_lim = float(mwl.get("mwl_c_lim") or max(45.0, float(np.nanmax(rms_c)) * 1.15))
    ext_xy = [float(x_mm[0]), float(x_mm[-1]), float(y_mm[0]), float(y_mm[-1])]
    idx_uv = int(np.argmin(np.abs(lams - 350.0)))
    idx_h = int(np.argmin(np.abs(lams - 1640.0)))
    idx_co = int(np.argmin(np.abs(lams - 4650.0)))

    with plt.rc_context(_rc_theme(dark=True, font_size=11.5)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])

        # Top row: 4 exact 1:1 square maps (2.82 x 2.82 in) across the width
        sq = 2.82
        y_top = 4.46
        x_pos = (0.76, 4.56, 7.92, 11.90)
        cb_w = 0.13

        # 1) UV 350 nm
        ax = fig.add_axes([x_pos[0] / 16.0, y_top / 9.0, sq / 16.0, sq / 9.0])
        u0, u1 = np.percentile(I_uv, [1.0, 99.3])
        if u1 <= u0:
            u0, u1 = 0.6, 1.4
        im = ax.imshow(I_uv.T, origin="lower", extent=ext_xy, cmap="magma",
                       vmin=u0, vmax=u1, interpolation="bicubic", aspect="equal")
        ax.set_xlabel("$x$ [Mm]"); ax.set_ylabel("$y$ [Mm]")
        ax.set_title(rf"Near-UV 350 nm" + "\n" + rf"($\delta I_\mathrm{{rms}}={rms_c[idx_uv]:.1f}\%$)",
                     fontsize=10.0, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([(x_pos[0] + sq + 0.08) / 16.0, y_top / 9.0, cb_w / 16.0, sq / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.ax.tick_params(labelsize=8.8)

        # 2) CIE 1931 true-color RGB (380-650 nm, standard sRGB)
        ax = fig.add_axes([x_pos[1] / 16.0, y_top / 9.0, sq / 16.0, sq / 9.0])
        ax.imshow(np.transpose(rgb_srgb, (1, 0, 2)), origin="lower", extent=ext_xy,
                  interpolation="bicubic", aspect="equal")
        ax.set_xlabel("$x$ [Mm]")
        ax.tick_params(axis="y", labelleft=False)
        ax.set_title("True-Color RGB\n(CIE 1931, average at full brightness)", fontsize=10.0, fontweight="bold", pad=5)

        # 3) Near-IR H-band 1.64 um (H- opacity minimum)
        ax = fig.add_axes([x_pos[2] / 16.0, y_top / 9.0, sq / 16.0, sq / 9.0])
        h0, h1 = np.percentile(I_h, [1.0, 99.3])
        if h1 <= h0:
            h0, h1 = 0.8, 1.2
        im = ax.imshow(I_h.T, origin="lower", extent=ext_xy, cmap="inferno",
                       vmin=h0, vmax=h1, interpolation="bicubic", aspect="equal")
        ax.set_xlabel("$x$ [Mm]")
        ax.tick_params(axis="y", labelleft=False)
        ax.set_title(rf"H-Band 1.64 $\mu$m ($\mathrm{{H}}^-$ min)" + "\n"
                     + rf"($\delta I_\mathrm{{rms}}={rms_c[idx_h]:.1f}\%$)",
                     fontsize=10.0, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([(x_pos[2] + sq + 0.08) / 16.0, y_top / 9.0, cb_w / 16.0, sq / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.ax.tick_params(labelsize=8.8)

        # 4) CO fundamental band 4.65 um (upper photosphere)
        ax = fig.add_axes([x_pos[3] / 16.0, y_top / 9.0, sq / 16.0, sq / 9.0])
        k0, k1 = np.percentile(I_co, [1.0, 99.3])
        if k1 <= k0:
            k0, k1 = 0.8, 1.2
        im = ax.imshow(I_co.T, origin="lower", extent=ext_xy, cmap="inferno",
                       vmin=k0, vmax=k1, interpolation="bicubic", aspect="equal")
        ax.set_xlabel("$x$ [Mm]")
        ax.tick_params(axis="y", labelleft=False)
        ax.set_title(rf"CO Band 4.65 $\mu$m (upper photosphere)" + "\n"
                     + rf"($\delta I_\mathrm{{rms}}={rms_c[idx_co]:.1f}\%$)",
                     fontsize=10.0, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([(x_pos[3] + sq + 0.08) / 16.0, y_top / 9.0, cb_w / 16.0, sq / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.ax.tick_params(labelsize=8.8)
        cb.set_label(r"$I_\lambda / \langle I_\lambda\rangle$", color=th["fg"])

        # Bottom-left: Granulation RMS contrast vs wavelength (fixed per-run axes)
        ax = fig.add_axes([0.86 / 16.0, 0.68 / 9.0, 6.45 / 16.0, 2.70 / 9.0])
        ax.plot(lams, rms_c, "o-", color=th["accent_c"], lw=2.3, ms=5.0)
        ax.fill_between(lams, 0.0, rms_c, color=th["accent_c"], alpha=0.16)
        for lmark, lbl, col in [(350, "UV", "#A78BFA"), (550, "V", "#34D399"),
                                (1640, "H-min", "#F87171"), (4650, "CO", "#F4A261")]:
            ax.axvline(lmark, color=col, ls=":", lw=1.2, alpha=0.8)
            ax.text(lmark * (0.975 if lmark == 4650 else 1.025), c_lim * 0.94, lbl, color=col, fontsize=8.6, va="top",
                    ha="right" if lmark == 4650 else "left")
        ax.set_xscale("log")
        ax.set_xlim(320.0, 5000.0)
        ticks = [350, 550, 800, 1250, 1640, 2200, 3700, 4650]
        ax.set_xticks(ticks); ax.set_xticklabels([str(k) for k in ticks])
        ax.minorticks_off()
        ax.set_ylim(0.0, c_lim)
        ax.set_xlabel(r"Wavelength $\lambda$ [nm]")
        ax.set_ylabel(r"Granulation contrast $\delta I_\mathrm{rms}$ [%]")
        ax.set_title("Granulation Intensity Contrast vs. Wavelength (UV to CO Band)", fontsize=10.8, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

        # Bottom-right: Formation-height contribution functions C_I(z) (fixed per-run axes)
        ax = fig.add_axes([8.35 / 16.0, 0.68 / 9.0, 6.85 / 16.0, 2.70 / 9.0])
        for lam_k, lbl, col, ls in [
            (350.0, "350 nm (Near-UV)", "#A78BFA", "-"),
            (550.0, "550 nm (Optical V)", "#34D399", "-"),
            (1640.0, r"1640 nm (H-band $\mathrm{H}^-$ min)", "#F87171", "-"),
            (4650.0, "4650 nm (CO band)", "#F4A261", "-"),
        ]:
            if lam_k in cf_curves:
                ax.plot(np.asarray(cf_curves[lam_k], dtype=np.float64), z_mm, color=col, lw=2.1, ls=ls, label=lbl)
        ax.axhline(0.0, color=th["tau_c"], ls=":", lw=1.0, alpha=0.8)
        z_span = 5.5 * hp_mm
        ax.set_ylim(max(float(z_mm[0]), -z_span), min(float(z_mm[-1]), z_span))
        ax.set_xlim(0.0, 1.08)
        ax.set_xlabel("Normalized intensity contribution function $C_I(z)$")
        ax.set_ylabel("Height $z$ [Mm]")
        ax.set_title(r"Photospheric Formation Height by Wavelength (Deepest at 1.64 $\mu$m)",
                     fontsize=10.5, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        # below the formation height of the deepest band (1.64 um) all curves are 0: the free corner in every star
        ax.legend(fontsize=8.8, loc="lower right", framealpha=0.90)

        _title(fig, f"{title}   Multi-wavelength surface & formation heights", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def render_mlt_thermo_frame(
    path: str,
    t: float,
    x_mm: np.ndarray,
    z_mm: np.ndarray,
    mlt: dict,
    teff_now: float,
    teff_in: float,
    title: str,
    width_px: int = 1600,
    height_px: int = 900,
    t_unit_s: float = 60.0,
    t_unit: str = "min",
    subtitle: str = "",
) -> None:
    """Movie 15 (box-in-a-star): Gamma_1(x,z) H-ionization front, nabla vs nabla_ad, <Gamma_1>(z) & velocity split."""
    th = _DARK_THEME
    g1_xz = np.asarray(mlt["g1_xz"], dtype=np.float64)
    z_tau1_xz = np.asarray(mlt["z_tau1_xz"], dtype=np.float64)
    nabla = np.asarray(mlt["nabla"], dtype=np.float64)
    nabla_ad = np.asarray(mlt["nabla_ad"], dtype=np.float64)
    g1_1d = np.asarray(mlt["g1_1d"], dtype=np.float64)
    vz_up = np.asarray(mlt["vz_up"], dtype=np.float64)
    vz_dn = np.asarray(mlt["vz_dn"], dtype=np.float64)
    vz_rms = np.asarray(mlt["vz_rms"], dtype=np.float64)
    cs_1d = np.asarray(mlt["cs_1d"], dtype=np.float64)
    cs_lim = float(mlt.get("cs_lim") or max(18.0, float(np.nanpercentile(cs_1d, 95.0)) * 1.15))

    with plt.rc_context(_rc_theme(dark=True, font_size=11.5)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])

        # Top-left: Corrugated H-ionization front Gamma_1(x, z) on y = 0
        ax = fig.add_axes([0.92 / 16.0, 4.48 / 9.0, 5.85 / 16.0, 2.90 / 9.0])
        im = _bicubic_map(ax, x_mm, z_mm, g1_xz, cmap="magma", vmin=1.12, vmax=1.67)
        if np.any(np.isfinite(z_tau1_xz)):
            ax.plot(x_mm, z_tau1_xz, color=th["tau_c"], ls="--", lw=1.25, alpha=0.95)
        ax.set_ylabel("Height $z$ [Mm]")
        ax.set_xlabel("$x$ [Mm]")
        ax.set_title(r"Adiabatic Index $\Gamma_1(x, z)$, $y=0$  (dark dip: corrugated H-ionization zone)",
                     fontsize=10.3, fontweight="bold", pad=5)
        cb = fig.colorbar(im, cax=fig.add_axes([6.87 / 16.0, 4.48 / 9.0, 0.17 / 16.0, 2.90 / 9.0]))
        cb.outline.set_edgecolor(th["spine_c"]); cb.set_label(r"$\Gamma_1$", color=th["fg"])

        # Top-right: Temperature gradients nabla vs nabla_ad (fixed [-0.1, 1.2] x-axis)
        ax = fig.add_axes([8.55 / 16.0, 4.48 / 9.0, 6.55 / 16.0, 2.90 / 9.0])
        ax.plot(nabla, z_mm, color=th["accent_c"], lw=2.3, label=r"3D mean $\nabla = \mathrm{d}\ln T / \mathrm{d}\ln P$")
        ax.plot(nabla_ad, z_mm, color=th["tau_c"], lw=2.1, ls="--", label=r"adiabatic $\nabla_\mathrm{ad}$ (EOS)")
        ax.fill_betweenx(z_mm, nabla_ad, nabla, where=nabla > nabla_ad, color="#F85149", alpha=0.22,
                         label=r"superadiabatic ($\nabla > \nabla_\mathrm{ad}$)")
        ax.axhline(0.0, color="#FFFFFF", ls=":", lw=0.9, alpha=0.6)
        ax.set_xlim(-0.1, 1.2)
        ax.set_xlabel(r"Temperature gradient $\nabla$")
        ax.set_ylabel("Height $z$ [Mm]")
        ax.set_title("Superadiabatic Layer & Schwarzschild Instability Boundary", fontsize=10.8, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8.9, loc="upper right", framealpha=0.90)

        # Bottom-left: Mean Gamma_1 vs z (fixed [1.08, 1.72] x-axis)
        ax = fig.add_axes([0.92 / 16.0, 0.68 / 9.0, 6.45 / 16.0, 2.86 / 9.0])
        ax.plot(g1_1d, z_mm, color=th["vrms_c"], lw=2.3, label=r"$\langle\Gamma_1\rangle$ (H-ionization dip)")
        ax.axvline(5.0 / 3.0, color="#FFFFFF", ls=":", lw=1.0, alpha=0.55, label=r"monatomic ideal gas ($5/3$)")
        ax.axvline(4.0 / 3.0, color="#F85149", ls="--", lw=1.0, alpha=0.65, label=r"dynamical limit ($4/3$)")
        ax.axhline(0.0, color=th["tau_c"], ls=":", lw=1.0, alpha=0.8)
        ax.set_xlim(1.08, 1.72)
        ax.set_xlabel(r"Mean adiabatic index $\langle\Gamma_1\rangle$")
        ax.set_ylabel("Height $z$ [Mm]")
        ax.set_title(r"Equation-of-State Ionization Zone ($\Gamma_1$ vs. Height)", fontsize=10.8, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8.8, loc="upper left", framealpha=0.90)

        # Bottom-right: Upflow vs downflow speed split & sound speed (fixed per-run x-axis)
        ax = fig.add_axes([8.55 / 16.0, 0.68 / 9.0, 6.55 / 16.0, 2.86 / 9.0])
        ax.plot(vz_up, z_mm, color="#58A6FF", lw=2.1, label=r"mean upflow $\langle v_z\rangle_{>0}$")
        ax.plot(vz_dn, z_mm, color="#F85149", lw=2.1, label=r"mean downflow $\langle -v_z\rangle_{<0}$")
        ax.plot(vz_rms, z_mm, color="#FFFFFF", lw=2.0, ls="--", label=r"RMS $v_{z,\mathrm{rms}}$")
        ax.plot(cs_1d, z_mm, color=th["accent_c"], lw=1.8, ls=":", label=r"sound speed $c_s$")
        ax.axhline(0.0, color=th["tau_c"], ls=":", lw=1.0, alpha=0.8)
        ax.set_xlim(0.0, cs_lim)
        ax.set_xlabel(r"Characteristic speed [km s$^{-1}$]")
        ax.set_ylabel("Height $z$ [Mm]")
        ax.set_title("Convective Velocity Asymmetry: Broad Upflows vs. Fast Downdrafts",
                     fontsize=10.6, fontweight="bold", pad=5)
        ax.grid(color=th["grid_c"], lw=0.55, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8.8, loc="upper right", framealpha=0.90)

        _title(fig, f"{title}   Thermodynamics, superadiabaticity & velocity split", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)
