"""Additional time-evolving 3D diagnostic movies for SPHERA-3D (box-in-a-star & star-in-a-box):

1. Optical-depth tomography (T and v_z/v_r on four constant log10 tau_Ross surfaces; Mollweide maps for global)
2. 3D cutaway (box or spherical octant cutaway with log T interior, tau_Ross = 1 contour) + 3D tau_Ross = 1 relief
3. Time-height / time-radius (Hovmöller) wave, convective flux/luminosity, and radial-oscillation evolution
4. 2D T - log10(tau_Ross) phase-space column density with upflow/downflow (outflow/inflow) split
"""

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LogNorm, PowerNorm, TwoSlopeNorm  # noqa: E402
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
) -> Dict[str, object]:
    """Extract compact host-NumPy payloads for all extra movies + tau_xz in one pass over log_tau_3d.

    Only small 2D slices and compact histograms are transferred to the host / pickled to FrameWriter workers.
    """
    from .backend import to_numpy

    rho, _, _, vz, _, P, T = prims[:7]
    lt3d = sampler.log_tau_3d(rho, T, P, chi, S)
    tau_xz = 10.0 ** np.asarray(to_numpy(lt3d[:, :, 0]), dtype=np.float64)

    # 1. Optical-depth tomography slices (4 levels)
    tomo_slices = []
    z_tau1_mm = None
    T_tau1 = None
    for L, desc in TOMO_LEVELS:
        T_s = np.asarray(to_numpy(_slice_on_tau_dev(xp, lt3d, T, L)), dtype=np.float64)
        vz_s = np.asarray(to_numpy(_slice_on_tau_dev(xp, lt3d, vz, L)), dtype=np.float64) / 1e5
        z_s = np.asarray(to_numpy(_z_on_tau_dev(xp, lt3d, sampler.z_d, L)), dtype=np.float64) / MM
        tomo_slices.append({"L": L, "desc": desc, "T": T_s, "vz": vz_s, "z_mm": z_s})
        if L == 0.0:
            z_tau1_mm = z_s
            T_tau1 = T_s

    # 2. 3D cutaway box faces + tau=1 relief
    cube = {
        "I_top": np.array(I_top, dtype=np.float64),
        "T_y0": np.asarray(to_numpy(T[:, :, 0]), dtype=np.float64),
        "T_xm": np.asarray(to_numpy(T[:, -1, :]), dtype=np.float64),
        "z_tau1_mm": z_tau1_mm,
        "T_tau1": T_tau1,
    }

    # 3. 2D T - log10(tau_Ross) phase-space histogram (stride columns on large grids to keep <= ~64x64 samples)
    nz, nx, ny = T.shape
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
        H2d[:, i], _ = np.histogram(Ti, bins=T_bins, density=True)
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
    phase = {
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
    return {"tau_xz": tau_xz, "tomo": tomo_slices, "cube": cube, "phase": phase}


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
            vlim = max(float(np.nanpercentile(np.abs(vz_s), 99)), 0.3)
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

        # Visual-only smoothing + bicubic upsampling onto a fine 160x160 mesh for smooth 3D rendering
        from scipy.ndimage import gaussian_filter

        n_surf = 160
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
        Zt = np.full_like(Xt, zm1)
        ax1.plot_surface(Xt, Yt, Zt, facecolors=plt.cm.afmhot(norm_I(np.clip(_face_avg(I_s), iv0, iv1))),
                         rstride=1, cstride=1, shade=False, antialiased=False)

        Zf, Xf = np.meshgrid(zu, xu, indexing="ij")
        Yf = np.full_like(Xf, ym0)
        ax1.plot_surface(Xf, Yf, Zf, facecolors=plt.cm.magma(norm_T(np.clip(_face_avg(T_y0_s), T_lo, T_hi))),
                         rstride=1, cstride=1, shade=False, antialiased=False)

        Zr, Yr = np.meshgrid(zu, yu, indexing="ij")
        Xr = np.full_like(Yr, xm1)
        ax1.plot_surface(Xr, Yr, Zr, facecolors=plt.cm.magma(norm_T(np.clip(_face_avg(T_xm_s), T_lo, T_hi))),
                         rstride=1, cstride=1, shade=False, antialiased=False)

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
        ax2.plot_surface(Xt, Yt, z_rel_km, facecolors=plt.cm.afmhot(norm_Ts(np.clip(_face_avg(T_t1_s), tv0, tv1))),
                         rstride=1, cstride=1, shade=True, antialiased=False)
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
            vlim = max(float(np.nanpercentile(np.abs(vz_m), 98)), 0.15)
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
        ax1.plot_surface(Xs, Ys, Zs, facecolors=plt.cm.afmhot(norm_Ts(np.clip(_face_avg(Tss), tv0, tv1))),
                         rstride=1, cstride=1, shade=True, antialiased=False, zorder=1)
        Xn, Yn, Zn, Tsn = _sphere_patch(np.linspace(0.0, 0.5 * math.pi, 56), np.linspace(0.0, 1.5 * math.pi, 120))
        ax1.plot_surface(Xn, Yn, Zn, facecolors=plt.cm.afmhot(norm_Ts(np.clip(_face_avg(Tsn), tv0, tv1))),
                         rstride=1, cstride=1, shade=True, antialiased=False, zorder=2)

        # Three watertight interior cutaway quadrant slices
        for Xc, Yc, Zc, Tc in ((X_xy, Y_xy, Z_xy, T_cut_xy),
                               (X_xz, Y_xz, Z_xz, T_cut_xz),
                               (X_yz, Y_yz, Z_yz, T_cut_yz)):
            ax1.plot_surface(Xc, Yc, Zc, facecolors=plt.cm.magma(norm_T(np.clip(_face_avg(Tc), T_lo, T_hi))),
                             rstride=1, cstride=1, shade=False, antialiased=False, zorder=4)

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
            ax1.tick_params(axis=axis, colors=th["sub_fg"], labelsize=10.5)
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
        ax2.plot_surface(Xf, Yf, Zf, facecolors=plt.cm.afmhot(norm_Ts(np.clip(_face_avg(Tsf), tv0, tv1))),
                         rstride=1, cstride=1, shade=True, antialiased=False)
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
            ax2.tick_params(axis=axis, colors=th["sub_fg"], labelsize=10.2)
        ax2.set_title(r"Corrugated $\tau_\mathrm{Ross} = 1$ Photosphere"
                      + f"\n($\\langle R\\rangle = {r_mean:.2f}\\,R_1$, peak-to-valley {ptp_r:.2f} $R_1$; dashed: $R_1$)",
                      fontsize=11.5, fontweight="bold", color=th["fg"], pad=4)

        sm_Ts = plt.cm.ScalarMappable(cmap="afmhot", norm=norm_Ts)
        cax2 = fig.add_axes([0.615, 0.082, 0.28, 0.022])
        cb2 = fig.colorbar(sm_Ts, cax=cax2, orientation="horizontal")
        cb2.outline.set_edgecolor(th["spine_c"])
        cb2.ax.tick_params(labelsize=9.2)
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
            vlim = max(float(np.nanpercentile(np.abs(vr_m), 98)), 0.5)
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
