"""Additional time-evolving 3D diagnostic movies for SPHERA-3D box-in-a-star models:

1. Optical-depth tomography (T and v_z on four constant log10 tau_Ross surfaces)
2. 3D cutaway box (emergent intensity top, log T sides, tau_Ross = 1 contour) + 3D tau_Ross = 1 relief
3. Time-height (Hovmöller) wave, convective flux, and radial-oscillation evolution
4. 2D T - log10(tau_Ross) phase-space column density with upflow/downflow split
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


def phase_bounds_from_ref(ref) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
    T_lo = max(float(np.min(T_on)) * 0.72, 500.0)
    T_hi = max(float(np.max(T_on)) * 1.32, T_lo * 1.5)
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
    with plt.rc_context(_rc_theme(dark=True, font_size=10.5)):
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
                         + f"\n{desc}", fontsize=9.8, pad=5)
            if col == 0:
                ax.set_ylabel("$y$ [Mm]")
            ax.text(0.03, 0.96, rf"$\langle T\rangle={t_mean:.0f}\pm{t_rms:.0f}$ K",
                    transform=ax.transAxes, ha="left", va="top", fontsize=8.3, color="white",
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
            ax.set_title(rf"$v_z$ at $\log_{{10}}\,\tau = {L:+.0f}$  ($v_{{z,\mathrm{{rms}}}} = {float(np.sqrt(np.nanmean(vz_s * vz_s))):.2f}$ km s$^{{-1}}$)",
                         fontsize=9.4, pad=4)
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
    with plt.rc_context(_rc_theme(dark=True, font_size=10.5)):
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

        # Target 96x96 mesh for smooth surfaces & fast Matplotlib 3D rendering on any box grid (64..240)
        n_surf = 96
        I_s = _resize_2d(I_rel, n_surf, n_surf)
        T_y0_s = _resize_2d(T_y0, n_surf, n_surf)
        T_xm_s = _resize_2d(T_xm, n_surf, n_surf)
        z_rel_km = _resize_2d(z_tau1_mm * 1000.0, n_surf, n_surf)
        T_t1_s = _resize_2d(T_tau1, n_surf, n_surf)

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
        ax1.plot_surface(Xt, Yt, Zt, facecolors=plt.cm.afmhot(norm_I(np.clip(I_s, iv0, iv1))),
                         rstride=1, cstride=1, shade=False, antialiased=False)

        Zf, Xf = np.meshgrid(zu, xu, indexing="ij")
        Yf = np.full_like(Xf, ym0)
        ax1.plot_surface(Xf, Yf, Zf, facecolors=plt.cm.magma(norm_T(np.clip(T_y0_s, T_lo, T_hi))),
                         rstride=1, cstride=1, shade=False, antialiased=False)

        Zr, Yr = np.meshgrid(zu, yu, indexing="ij")
        Xr = np.full_like(Yr, xm1)
        ax1.plot_surface(Xr, Yr, Zr, facecolors=plt.cm.magma(norm_T(np.clip(T_xm_s, T_lo, T_hi))),
                         rstride=1, cstride=1, shade=False, antialiased=False)

        ax1.plot(x_mm, np.full_like(x_mm, ym0 - 0.003 * (ym1 - ym0)), z_tau1_mm[:, 0],
                 color=th["tau_c"], lw=2.0, zorder=20)
        ax1.plot(np.full_like(y_mm, xm1 + 0.003 * (xm1 - xm0)), y_mm, z_tau1_mm[-1, :],
                 color=th["tau_c"], lw=2.0, zorder=20)

        edge_kw = dict(color="#FFFFFF", lw=0.7, alpha=0.45, zorder=25)
        ax1.plot([xm0, xm1], [ym0, ym0], [zm1, zm1], **edge_kw)
        ax1.plot([xm1, xm1], [ym0, ym1], [zm1, zm1], **edge_kw)
        ax1.plot([xm1, xm1], [ym0, ym0], [zm0, zm1], **edge_kw)

        ax1.set_box_aspect((max(xm1 - xm0, 1e-6), max(ym1 - ym0, 1e-6), max(zm1 - zm0, 1e-6) * 1.15))
        ax1.view_init(elev=25, azim=-52)
        ax1.set_xlim(xm0, xm1); ax1.set_ylim(ym0, ym1); ax1.set_zlim(zm0, zm1)
        ax1.set_xlabel("$x$ [Mm]", labelpad=5)
        ax1.set_ylabel("$y$ [Mm]", labelpad=5)
        ax1.set_zlabel("$z$ [Mm]", labelpad=5)
        for pane in (ax1.xaxis.pane, ax1.yaxis.pane, ax1.zaxis.pane):
            pane.fill = False
            pane.set_edgecolor(th["grid_c"])
        ax1.tick_params(colors=th["sub_fg"], labelsize=8.8)
        ax1.set_title(r"3D Cutaway Box: $I(\mu=1)$ top, $\log T$ sides, $\tau_\mathrm{Ross}=1$ (cyan)",
                      fontsize=11.0, fontweight="bold", color=th["fg"], pad=4)

        sm_T = plt.cm.ScalarMappable(cmap="magma", norm=norm_T)
        cax1 = fig.add_axes([0.502, 0.16, 0.013, 0.54])
        cb1 = fig.colorbar(sm_T, cax=cax1)
        tks, lbls = _log_T_ticks(T_lo, T_hi)
        cb1.set_ticks(tks); cb1.set_ticklabels(lbls); cb1.minorticks_off()
        cb1.outline.set_edgecolor(th["spine_c"]); cb1.set_label("$T$ [K] (sides)", color=th["fg"])

        # --- Right: 3D Corrugated tau_Ross = 1 Surface Relief ---
        ax2 = fig.add_axes([0.555, 0.145, 0.39, 0.67], projection="3d", facecolor=th["bg"])
        ax2.set_facecolor(th["bg"])
        tv0, tv1 = np.nanpercentile(T_t1_s, [1.5, 98.5])
        if not (math.isfinite(tv0) and math.isfinite(tv1)) or tv1 <= tv0 + 1.0:
            cm = float(np.nanmean(T_t1_s)) if np.any(np.isfinite(T_t1_s)) else 5000.0
            tv0, tv1 = cm - 50.0, cm + 50.0
        norm_Ts = plt.Normalize(vmin=tv0, vmax=tv1)
        ax2.plot_surface(Xt, Yt, z_rel_km, facecolors=plt.cm.afmhot(norm_Ts(np.clip(T_t1_s, tv0, tv1))),
                         rstride=1, cstride=1, shade=True, antialiased=False)
        ax2.view_init(elev=35, azim=-52)
        ax2.set_box_aspect((1.0, 1.0, 0.38))
        ptp_km = float(np.nanmax(z_rel_km) - np.nanmin(z_rel_km)) if np.any(np.isfinite(z_rel_km)) else 0.0
        if ptp_km < 1.0:
            zmid = float(np.nanmean(z_rel_km)) if np.any(np.isfinite(z_rel_km)) else 0.0
            ax2.set_zlim(zmid - 50.0, zmid + 50.0)
        ax2.set_xlabel("$x$ [Mm]", labelpad=5)
        ax2.set_ylabel("$y$ [Mm]", labelpad=5)
        ax2.set_zlabel(r"$z(\tau=1)$ [km]", labelpad=6)
        for pane in (ax2.xaxis.pane, ax2.yaxis.pane, ax2.zaxis.pane):
            pane.fill = False
            pane.set_edgecolor(th["grid_c"])
        ax2.tick_params(colors=th["sub_fg"], labelsize=8.5)
        ax2.set_title(r"Corrugated $\tau_\mathrm{Ross} = 1$ Surface Relief"
                      + f"\n(peak-to-valley {ptp_km:.0f} km, colored by $T$)",
                      fontsize=10.8, fontweight="bold", color=th["fg"], pad=4)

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

    with plt.rc_context(_rc_theme(dark=True, font_size=10.5)):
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
                     fontsize=10.8, fontweight="bold", pad=4)
        ax.legend(fontsize=8.8, loc="upper right", framealpha=0.85)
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
                     fontsize=10.8, fontweight="bold", pad=4)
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
                         fontsize=10.8, fontweight="bold", pad=4)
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
) -> None:
    """Movie 4: 2D T - log10(tau_Ross) column-density heatmap with upflow/downflow split."""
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

    with plt.rc_context(_rc_theme(dark=True, font_size=10.5)):
        fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])
        ax_top = fig.add_axes([1.22 / 16.0, 2.55 / 9.0, 12.95 / 16.0, 4.92 / 9.0])
        ax_bot = fig.add_axes([1.22 / 16.0, 0.65 / 9.0, 12.95 / 16.0, 1.62 / 9.0], sharex=ax_top)

        T_cen = 0.5 * (T_bins[:-1] + T_bins[1:])
        im = ax_top.pcolormesh(lt_grid, T_cen, H_norm, cmap="inferno",
                               norm=PowerNorm(gamma=0.45, vmin=0.005, vmax=1.0),
                               shading="gouraud", rasterized=True)
        ax_top.axvline(0.0, color=th["tau_c"], ls=":", lw=1.0, alpha=0.75)
        if np.any(np.isfinite(T_up)):
            ax_top.plot(lt_grid, T_up, color=th["teff_c"], ls="--", lw=1.8, label=r"upflows ($v_z > 0$)")
        if np.any(np.isfinite(T_dn)):
            ax_top.plot(lt_grid, T_dn, color=th["vrms_c"], ls="--", lw=1.8, label=r"downflows ($v_z < 0$)")
        if np.any(np.isfinite(T_mean)):
            ax_top.plot(lt_grid, T_mean, color="#FFFFFF", lw=2.1, label=r"$\langle\mathrm{3D}\rangle$ mean")
        ax_top.plot(ref_lt, ref_T, color="#A3E635", ls=":", lw=2.0, label="1D SPHERA reference")
        ax_top.set_ylim(float(T_bins[0]), float(T_bins[-1]))
        ax_top.set_ylabel("Temperature $T$ [K]")
        ax_top.set_title(r"Full 3D temperature distribution on $\tau_\mathrm{Ross}$ surfaces (normalized per $\log\tau$ slice)",
                         fontsize=11.2, fontweight="bold", pad=6)
        ax_top.legend(fontsize=9.5, loc="upper left", frameon=True, framealpha=0.88)
        ax_top.grid(color=th["grid_c"], lw=0.5, alpha=0.55)
        for sp in ("top", "right"):
            ax_top.spines[sp].set_visible(False)
        plt.setp(ax_top.get_xticklabels(), visible=False)

        cax = fig.add_axes([14.42 / 16.0, 2.55 / 9.0, 0.24 / 16.0, 4.92 / 9.0])
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_edgecolor(th["spine_c"]); cb.set_label("relative column density  (peak = 1)", color=th["fg"])

        # Bottom strip: upflow - downflow contrast & horizontal rms
        dT_ud = T_up - T_dn
        ax_bot.axvline(0.0, color=th["tau_c"], ls=":", lw=1.0, alpha=0.75)
        ax_bot.axhline(0.0, color=th["sub_fg"], ls="--", lw=0.8)
        if np.any(np.isfinite(dT_ud)):
            ax_bot.fill_between(lt_grid, 0.0, dT_ud, where=dT_ud >= 0, color=th["teff_c"], alpha=0.25, interpolate=True)
            ax_bot.fill_between(lt_grid, 0.0, dT_ud, where=dT_ud < 0, color=th["vrms_c"], alpha=0.25, interpolate=True)
            ax_bot.plot(lt_grid, dT_ud, color=th["accent_c"], lw=1.9,
                        label=r"$\langle T\rangle_\mathrm{up} - \langle T\rangle_\mathrm{down}$")
        if np.any(np.isfinite(T_std)):
            ax_bot.plot(lt_grid, T_std, color=th["fg"], lw=1.5, ls="--", label=r"horizontal $\sigma_T$")
        fin_d = dT_ud[np.isfinite(dT_ud)]
        fin_s = T_std[np.isfinite(T_std)]
        min_d = float(np.min(fin_d)) if fin_d.size else -100.0
        max_y = max(float(np.max(fin_d)) if fin_d.size else 200.0, float(np.max(fin_s)) if fin_s.size else 200.0)
        y_lo = min(min_d * 1.95, -200.0) if min_d < -20.0 else -100.0
        y_hi = max(max_y * 1.18, 250.0)
        ax_bot.set_ylim(y_lo, y_hi)
        neg_idx = np.where((lt_grid < -0.5) & np.isfinite(dT_ud) & (dT_ud < -25.0))[0]
        if neg_idx.size >= 5:
            mid_i = neg_idx[len(neg_idx) // 2]
            ax_bot.text(float(lt_grid[mid_i]), min_d * 1.15,
                        "reverse granulation (upflows cooler than downflows)",
                        color=th["vrms_c"], fontsize=8.6, ha="center", va="top", fontweight="bold")
        ax_bot.set_xlim(float(lt_grid[0]), float(lt_grid[-1]))
        ax_bot.set_xlabel(r"$\log_{10}\,\tau_\mathrm{Ross}$")
        ax_bot.set_ylabel(r"$\Delta T,\ \sigma_T$ [K]")
        ax_bot.grid(color=th["grid_c"], lw=0.5, alpha=0.65)
        for sp in ("top", "right"):
            ax_bot.spines[sp].set_visible(False)
        ax_bot.legend(fontsize=9.0, loc="upper left", frameon=True, framealpha=0.88)

        _title(fig, f"{title}   T–log τ phase-space density", t, t_unit_s, t_unit, teff_now, teff_in,
               subtitle, dark=True)
        fig.savefig(path, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)
