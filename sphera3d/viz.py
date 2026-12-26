"""PNG frames of the 3D model's evolution and their assembly into an MP4 video."""

import glob
import io
import os
import queue
import re
import subprocess
import threading
from collections import deque
from typing import Dict, List, Optional, Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LogNorm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

MM = 1.0e8


FONT_SIZE = 12       # base text size [pt] of the frames (matplotlib's default is 10)
LEGEND_SIZE = 10

_DARK_THEME = {
    "bg": "#0E1117",
    "panel_bg": "#141923",
    "fg": "#E6EDF3",
    "sub_fg": "#9BA6B8",
    "grid_c": "#263042",
    "spine_c": "#3B475C",
    "teff_c": "#FF6B6B",
    "nom_c": "#94A3B8",
    "vrms_c": "#4CC9F0",
    "vz_c": "#2EC4B6",
    "accent_c": "#F4A261",
    "tau_c": "#00F5D4",
}

_LIGHT_THEME = {
    "bg": "#FFFFFF",
    "panel_bg": "#FAFBFD",
    "fg": "#1A202C",
    "sub_fg": "#4A5568",
    "grid_c": "#DCE2EC",
    "spine_c": "#A0AEC0",
}


def _rc_theme(dark: bool = False, font_size: float = FONT_SIZE) -> dict:
    th = _DARK_THEME if dark else _LIGHT_THEME
    return {
        "font.size": font_size,
        "axes.facecolor": th["panel_bg"],
        "figure.facecolor": th["bg"],
        "savefig.facecolor": th["bg"],
        "text.color": th["fg"],
        "axes.labelcolor": th["fg"],
        "axes.edgecolor": th["spine_c"],
        "xtick.color": th["fg"],
        "ytick.color": th["fg"],
        "legend.facecolor": th["panel_bg"] if dark else "#FFFFFF",
        "legend.edgecolor": th["spine_c"] if dark else "#CBD5E0",
    }


def _canvas(width_px: int, height_px: int, facecolor: Optional[str] = None):
    """Figure of exactly width_px x height_px pixels on a 16 x 9 inch canvas (the dpi scales with the requested size,
    so text and panels keep their proportions at any resolution). Panels are placed at fixed positions (_axes), so
    they do not move from frame to frame when tick labels or numbers change."""
    dpi = min(width_px / 16.0, height_px / 9.0)
    kw = {"facecolor": facecolor} if facecolor is not None else {}
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, **kw)
    return fig, dpi


def _save_png(fig, path: str, dpi: float, facecolor: str) -> None:
    """fig.savefig as a PNG without the transparency channel (RGB; the figures are opaque, so nothing is lost: ~6%
    smaller files, written faster). matplotlib itself always writes RGBA."""
    from PIL import Image

    buf = io.BytesIO()
    fig.savefig(buf, format="rgba", dpi=dpi, facecolor=facecolor)            # the pixels savefig would write as PNG
    w, h = (int(v) for v in fig.get_size_inches() * dpi)                     # truncated, as matplotlib's canvas
    if buf.getbuffer().nbytes != 4 * w * h:
        w, h = (int(round(v)) for v in fig.get_size_inches() * dpi)
    Image.frombuffer("RGBA", (w, h), buf.getvalue(), "raw", "RGBA", 0, 1).convert("RGB").save(
        path, format="PNG", dpi=(dpi, dpi))


def _axes(fig, left: float, bottom: float, width: float, height: float):
    """Axes at a fixed position given in inches on the 16 x 9 inch canvas."""
    return fig.add_axes([left / 16.0, bottom / 9.0, width / 16.0, height / 9.0])


def _bicubic_weights(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(len(q), len(x)) weights of the cubic B-spline (the filter of imshow's interpolation="bicubic") at the positions
    q between the increasing sample positions x; x may be unevenly spaced: the spline runs over the sample number."""
    n = len(x)
    num = np.arange(n, dtype=np.float64)
    if n > 2 and np.all(np.diff(x) > 0.0):
        from scipy.interpolate import PchipInterpolator
        u = PchipInterpolator(x, num)(q)
    else:
        u = np.interp(q, x, num)
    u = np.clip(u, 0.0, n - 1.0)
    i = np.floor(u).astype(np.int64)
    f = u - i
    W = np.zeros((len(q), n))
    rows = np.arange(len(q))
    for off, w in ((-1, (1.0 - f) ** 3), (0, 4.0 - 6.0 * f ** 2 + 3.0 * f ** 3),
                   (1, 1.0 + 3.0 * f + 3.0 * f ** 2 - 3.0 * f ** 3), (2, f ** 3)):
        np.add.at(W, (rows, np.clip(i + off, 0, n - 1)), w / 6.0)
    return W


def _bicubic_map(ax, x, y, field, cmap, norm=None, vmin=None, vmax=None, log_x: bool = False):
    """Colour map of field (len(y), len(x)) on increasing, possibly uneven x and y with bicubic smoothing, drawn at the
    pixels of ax; returns the mappable for the colour bar.

    pcolormesh(shading="gouraud"), used for these maps until 2026-12-23, blends the colours of neighbouring points
    linearly: cells stayed visible where the colours change fast (symmetric log scales, shocks, steep fronts). Here the
    colour-scale position norm(field) is smoothed with the filter of imshow's "bicubic", which the horizontal maps use: it
    never leaves the range of the surrounding values (no artificial halos). Non-finite points stay blank.
    log_x: ax gets a logarithmic x axis."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if norm is None:
        norm = plt.Normalize(vmin=vmin, vmax=vmax)
    if len(x) < 2 or len(y) < 2 or not (x[-1] > x[0] and y[-1] > y[0]):
        return ax.pcolormesh(x, y, field, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
    f = np.asarray(field, dtype=np.float64)
    ok = np.isfinite(f)
    g = np.ma.filled(np.ma.masked_invalid(norm(np.clip(np.where(ok, f, norm.vmin), norm.vmin, norm.vmax))), 0.0)
    fig = ax.figure
    pos = ax.get_position()
    n_x = max(int(round(pos.width * fig.get_figwidth() * fig.dpi)), 2)
    n_y = max(int(round(pos.height * fig.get_figheight() * fig.dpi)), 2)
    u = np.log(x) if log_x else x
    if log_x:                                            # images need a linear axis: a fine mesh of ~2 pixel cells
        n_x, n_y = max(n_x // 2, 2), max(n_y // 2, 2)
    ue, ye = np.linspace(u[0], u[-1], n_x + 1), np.linspace(y[0], y[-1], n_y + 1)
    Wx = _bicubic_weights(0.5 * (ue[1:] + ue[:-1]), u)
    Wy = _bicubic_weights(0.5 * (ye[1:] + ye[:-1]), y)
    img = Wy @ np.where(ok, g, 0.0) @ Wx.T
    if not ok.all():
        w = Wy @ ok.astype(np.float64) @ Wx.T
        img = np.where(w > 0.5, img / np.maximum(w, 1e-12), np.nan)
    img = np.ma.masked_invalid(img)
    if log_x:
        ax.set_xscale("log")
        ax.pcolormesh(np.exp(ue), ye, img, cmap=cmap, vmin=0.0, vmax=1.0, shading="flat", rasterized=True)
    else:
        ax.imshow(img, origin="lower", extent=(x[0], x[-1], y[0], y[-1]), aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0,
                  interpolation="nearest")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    return sm


def _colorbar(fig, im, ax, label=None, spine_c: Optional[str] = None, fg: Optional[str] = None):
    """Colour bar at a fixed position just right of ax, with the height of ax."""
    x0, y0, w, h = ax.get_position().bounds
    cax = fig.add_axes([x0 + w + 0.09 / 16.0, y0, 0.19 / 16.0, h])
    cb = fig.colorbar(im, cax=cax)
    if spine_c is not None:
        cb.outline.set_edgecolor(spine_c)
        cb.outline.set_linewidth(0.7)
    if label:
        kw = {"color": fg} if fg is not None else {}
        cb.set_label(label, **kw)
    return cb


SUBTITLE_SIZE = 12   # [pt] the two lines of input parameters under the frame title


def _title(fig, title, t, t_unit_s, t_unit, teff_now, teff_input, subtitle="", dark: bool = False):
    """Bold first line: run name, time, current and input Teff; below it (two lines, matplotlib mathtext) the run's
    input parameters, from input_summary."""
    th = _DARK_THEME if dark else _LIGHT_THEME
    fig.suptitle(f"{title}    t = {t / t_unit_s:.2f} {t_unit}    "
                 + r"$\mathbf{T}_\mathbf{eff}$" + f" = {teff_now:.1f} K   (input {teff_input:.0f} K)",
                 fontsize=16.5, fontweight="bold", y=0.985, color=th["fg"])
    if subtitle:
        renderer = fig.canvas.get_renderer()
        for k, line in enumerate(subtitle.split("\n")[:2]):
            txt = fig.text(0.5, 0.938 - k * 0.032, line, ha="center", va="top",
                           fontsize=SUBTITLE_SIZE, color=th["sub_fg"])
            # shrink the font if the line is wider than the frame, so it is never cut off
            width = txt.get_window_extent(renderer=renderer).width / fig.bbox.width
            if width > 0.98:
                txt.set_fontsize(max(8.0, SUBTITLE_SIZE * 0.98 / width))
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.870, 0.870], color=th["grid_c"], lw=1.0,
                              transform=fig.transFigure))


def _signed(v: float) -> str:
    """+0.25 / \u22120.50 (typographic minus)."""
    return f"{float(v):+.2f}".replace("-", "\u2212")


def _sci_tex(v: float, digits: int = 5) -> str:
    """1.6605e9 -> '1.6605 \u00d7 10$^{9}$' (mathtext)."""
    m, e = f"{float(v):.{digits - 1}e}".split("e")
    m = m.rstrip("0").rstrip(".")
    return f"{m} \u00d7 10$^{{{int(e)}}}$"


def input_summary(cfg, model: str, s_bottom: float = None, s_source: str = "", L_tuned_lsun: float = None) -> str:
    """Two lines (matplotlib mathtext) with the run's input parameters for the frame titles: the star (Teff, log g,
    composition, v_micro, solar mixture; mass and luminosity for the star-in-a-box model) and the model (grid,
    numerics, radiative transfer, opacity bins, bottom / core entropy). model: "box-in-star" or "star-in-box";
    s_bottom [erg/g/K] with s_source (e.g. "1D adiabat", "set"); L_tuned_lsun: luminosity the core adiabat is tuned
    to (star in a box without s_bottom)."""
    sep = ",   "
    star = [r"$T_\mathrm{eff}$" + f" = {cfg.teff:.0f} K", r"$\log\,g$" + f" = {cfg.logg:.2f}",
            f"[M/H] = {_signed(cfg.m_h)}", r"[$\alpha$/M] = " + _signed(cfg.alpha_m), f"[C/M] = {_signed(cfg.c_m)}"]
    if cfg.o_m is not None:
        star.append(f"[O/M] = {_signed(cfg.o_m)}")
    star.append(r"$v_\mathrm{micro}$" + f" = {cfg.vmicro:g} km s" + r"$^{-1}$")
    star.append(f"solar mixture {cfg.solar_abundances}")
    n_bins = len(cfg.bin_edges) + 1
    scheme = "WENO5-Z + HLLC-LM" if cfg.hydro_scheme == "weno5" else "MUSCL-Hancock + HLLC"
    if model == "star-in-box":
        # mass (and luminosity) start the second line, which is shorter
        mod = [f"M = {cfg.mass_msun:.3g} M" + r"$_\odot$"]
        if cfg.luminosity_lsun is not None:
            mod.append(f"L = {cfg.luminosity_lsun:.4g} L" + r"$_\odot$")
        mod += [f"grid {cfg.nx}\u00b3, box \u00b1{cfg.global_box_half_width:.3g} " + r"$R_1$",
                scheme, f"{cfg.global_n_rays} rays", f"{n_bins} opacity bins"]
        if cfg.global_self_gravity:
            mod.append("self-gravity")
    else:
        rays = f"{cfg.n_mu} \u00d7 {cfg.n_phi} rays" + (f" + {cfg.n_tangent} tangent" if cfg.rt_geometry == "spherical"
                                                       else "")
        geo = cfg.rt_geometry + (" (auto)" if getattr(cfg, "rt_geometry_auto", False) else "")
        mod = [f"grid {cfg.nx} \u00d7 {cfg.ny} \u00d7 {cfg.nz}", scheme, f"{geo} RT, {rays}", f"{n_bins} opacity bins"]
    if s_bottom is not None:
        mod.append((r"$s_\mathrm{core}$" if model == "star-in-box" else r"$s_\mathrm{bottom}$") + " = "
                   + _sci_tex(s_bottom) + r" erg g$^{-1}$ K$^{-1}$" + (f" ({s_source})" if s_source else ""))
    elif L_tuned_lsun is not None:
        mod.append(f"core adiabat tuned to L = {L_tuned_lsun:.4g} L" + r"$_\odot$")
    return "Input:  " + sep.join(star) + "\n" + sep.join(mod)


def _time_axis(ax, t_unit, dark: bool = False, show_xlabel: bool = True):
    th = _DARK_THEME if dark else _LIGHT_THEME
    if show_xlabel:
        ax.set_xlabel(f"Time [{t_unit}]")
    ax.grid(color=th["grid_c"], lw=0.6, alpha=0.85)
    ax.margins(x=0.015)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _log_T_ticks(vmin: float, vmax: float):
    """Clean, non-overlapping log-scale temperature ticks and compact labels ('3k', '10k', ...) spanning [vmin, vmax]."""
    lo, hi = max(float(vmin), 1.0), max(float(vmax), float(vmin) * 1.01)
    span = np.log10(hi / lo)
    if span > 1.3:
        mantissas = (1.0, 2.0, 5.0)
    elif span >= 0.35:
        mantissas = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0)
    else:
        mantissas = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
    d_lo = int(np.floor(np.log10(lo)))
    d_hi = int(np.ceil(np.log10(hi)))
    raw = [m * (10.0 ** d) for d in range(d_lo, d_hi + 1) for m in mantissas]
    cands = [v for v in raw if lo <= v <= hi]
    # filter out ticks that sit too close in log space
    min_gap = 0.08 * span
    ticks: List[float] = []
    for v in cands:
        if not ticks or np.log10(v / ticks[-1]) >= min_gap:
            ticks.append(v)
    if len(ticks) < 3:
        ticks = [float(v) for v in np.geomspace(lo, hi, 5)]
    labels = []
    for v in ticks:
        if v >= 1000.0:
            vk = v / 1000.0
            labels.append(f"{int(round(vk))}k" if abs(vk - round(vk)) < 1e-3 else f"{vk:.3g}k")
        else:
            labels.append(f"{v:.3g}")
    return ticks, labels


def _T_slice_map(ax, x_mm, z_mm, T_xz):
    """Smooth log-scale temperature slice on the true stretched z grid; returns (mappable, T_lo, T_hi)."""
    T_pos = np.maximum(np.asarray(T_xz, dtype=np.float64), 1.0)
    T_lo = max(float(np.percentile(T_pos, 0.5)), 200.0)
    T_hi = max(float(np.percentile(T_pos, 99.8)), T_lo * 1.2)
    return _bicubic_map(ax, x_mm, z_mm, T_pos, cmap="magma", norm=LogNorm(vmin=T_lo, vmax=T_hi)), T_lo, T_hi


def render_temperature_slice_frame(path: str, x_mm: np.ndarray, z_mm: np.ndarray, T_xz: np.ndarray,
                                   width_px: int = 1600, height_px: int = 900) -> None:
    """The temperature panel of frame_*.png alone (same colours), as large as fits into the image in its true
    proportions; the rest of the image is black. No text, axes or lines."""
    fig, dpi = _canvas(width_px, height_px, facecolor="black")
    aspect = float(x_mm[-1] - x_mm[0]) / float(z_mm[-1] - z_mm[0])
    w = min(int(round(height_px * aspect)), width_px)                  # whole pixels: sharp edges
    h = min(int(round(width_px / aspect)), height_px)
    ax = fig.add_axes([((width_px - w) // 2) / width_px, ((height_px - h) // 2) / height_px, w / width_px, h / height_px])
    _T_slice_map(ax, x_mm, z_mm, T_xz)
    ax.set_xlim(float(x_mm[0]), float(x_mm[-1]))
    ax.set_ylim(float(z_mm[0]), float(z_mm[-1]))
    ax.set_axis_off()
    _save_png(fig, path, dpi=dpi, facecolor="black")
    plt.close(fig)


def _render_frame(path: str, t: float, x_mm: np.ndarray, y_mm: np.ndarray, z_mm: np.ndarray, I_top: np.ndarray,
                 T_xz: np.ndarray, vx_xz: np.ndarray, vz_xz: np.ndarray, vz_surface: np.ndarray, z_surface_mm: float,
                 hist: Dict[str, List[float]], teff_nominal: float, title: str,
                 width_px: int = 1600, height_px: int = 900, t_unit_s: float = 60.0, t_unit: str = "min",
                 subtitle: str = "", tau_xz: Optional[np.ndarray] = None, show_arrows: bool = True) -> None:
    """One frame of exactly width_px x height_px pixels: emergent intensity and v_z near the surface (left), the
    vertical T slice with velocities (centre, full height), Teff(t) and velocities(t) (right)."""
    th = _DARK_THEME
    fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])
    # fixed panel positions [inch]: maps 2.82 x 2.82 at the left, the slice 4.25 x 6.70 in the centre, plots at the
    # right; the panels end below the header divider rule, leaving room for the title and two subtitle lines
    a_I, a_v = _axes(fig, 0.82, 4.50, 2.82, 2.82), _axes(fig, 0.82, 0.62, 2.82, 2.82)
    a_T = _axes(fig, 5.68, 0.62, 4.25, 6.70)
    a_te, a_vel = _axes(fig, 11.75, 4.55, 4.00, 2.77), _axes(fig, 11.75, 0.62, 4.00, 2.77)
    ext_xy = [float(x_mm[0]), float(x_mm[-1]), float(y_mm[0]), float(y_mm[-1])]

    ax = a_I
    I_rel = I_top / max(float(np.mean(I_top)), 1e-300)
    vmin_I = float(np.percentile(I_rel, 1))
    vmax_I = float(np.percentile(I_rel, 99.2))
    if vmax_I <= vmin_I + 1e-12:
        vmin_I, vmax_I = vmin_I - 0.1, vmax_I + 0.1
    im = ax.imshow(I_rel.T, origin="lower", extent=ext_xy, cmap="afmhot",
                   interpolation="bicubic", vmin=vmin_I, vmax=vmax_I)
    ax.set_title(r"Emergent intensity $I(\mu=1)/\langle I\rangle$"
                 + f"\ncontrast {100 * np.std(I_rel):.1f}%", fontsize=11.5, pad=7)
    ax.set_xlabel("$x$ [Mm]"); ax.set_ylabel("$y$ [Mm]")
    _colorbar(fig, im, ax, spine_c=th["spine_c"], fg=th["fg"])

    ax = a_v
    vz_k = np.asarray(vz_surface, dtype=np.float64) / 1e5
    lim = max(float(np.percentile(np.abs(vz_k), 99)), 0.1)
    im = ax.imshow(vz_k.T, origin="lower", extent=ext_xy, cmap="RdBu_r",
                   interpolation="bicubic", vmin=-lim, vmax=lim)
    if np.any(np.isfinite(vz_k)) and float(np.nanmin(vz_k)) < 0.0 < float(np.nanmax(vz_k)):
        ax.contour(x_mm, y_mm, vz_k.T, levels=[0.0], colors=["#000000"], linewidths=0.35, alpha=0.25)
    ax.set_title(rf"Vertical velocity $v_z$ at $z = {z_surface_mm:.2f}$ Mm"
                 + "\n(red = upflow, blue = downflow)", fontsize=11.5, pad=7)
    ax.set_xlabel("$x$ [Mm]"); ax.set_ylabel("$y$ [Mm]")
    _colorbar(fig, im, ax, r"$v_z$ [km s$^{-1}$]", spine_c=th["spine_c"], fg=th["fg"])

    ax = a_T
    # smooth log-scale temperature on the true stretched z grid, velocity quiver arrows,
    # and the corrugated tau_Ross = 1 optical surface (when provided)
    im, T_lo, T_hi = _T_slice_map(ax, x_mm, z_mm, T_xz)
    if show_arrows:
        step_x = max(1, len(x_mm) // 16)
        step_z = max(1, len(z_mm) // 16)
        ax.quiver(x_mm[::step_x], z_mm[::step_z], vx_xz[::step_z, ::step_x] / 1e5, vz_xz[::step_z, ::step_x] / 1e5,
                  color="limegreen", scale=60, width=0.003)
    ax.axhline(z_surface_mm, color="w", lw=0.65, ls="--", alpha=0.45)
    has_tau = False
    if tau_xz is not None:
        tau_arr = np.asarray(tau_xz, dtype=np.float64)
        fin = tau_arr[np.isfinite(tau_arr)]
        if fin.size and float(np.min(fin)) < 1.0 < float(np.max(fin)):
            ax.contour(x_mm, z_mm, np.log10(np.maximum(tau_arr, 1e-30)), levels=[0.0],
                       colors=[th["tau_c"]], linewidths=1.35)
            has_tau = True
    ax.set_xlim(float(x_mm[0]), float(x_mm[-1]))
    ax.set_ylim(float(z_mm[0]), float(z_mm[-1]))
    t_head = r"Temperature (log) and velocity, $y = 0$" if show_arrows else r"Temperature (log), $y = 0$"
    if has_tau:
        ax.set_title(t_head + "\n" + r"(cyan line: $\tau_\mathrm{Ross} = 1$; dashed: $v_z$ map height)",
                     fontsize=11.5, pad=7)
    else:
        ax.set_title(t_head + "\n" + r"(dashed: surface layer of the $v_z$ map)", fontsize=11.5, pad=7)
    ax.set_xlabel("$x$ [Mm]")
    ax.set_ylabel(r"Height $z$ [Mm]  ($0 = \tau_\mathrm{Ross}=1$ of 1D model)")
    cb = _colorbar(fig, im, ax, "$T$ [K]  (log scale)", spine_c=th["spine_c"], fg=th["fg"])
    ticks, labels = _log_T_ticks(T_lo, T_hi)
    cb.set_ticks(ticks)
    cb.set_ticklabels(labels)
    cb.minorticks_off()

    tt = np.asarray(hist["t"], dtype=np.float64) / t_unit_s
    teff_arr = np.asarray(hist["teff"], dtype=np.float64)
    ax = a_te
    # the part of the averaging window covered so far (until 2026-12-25 always the second half of the time shown)
    win = hist.get("avg_window")
    win = None if win is None or not len(tt) or float(tt[-1]) <= win[0] / t_unit_s else (
        win[0] / t_unit_s, min(win[1] / t_unit_s, float(tt[-1])))
    if win:
        ax.axvspan(*win, color=th["nom_c"], alpha=0.09, label="averaging window")
    ax.axhspan(teff_nominal * 0.99, teff_nominal * 1.01, color=th["nom_c"], alpha=0.14)
    ax.axhline(teff_nominal, color=th["nom_c"], ls="--", lw=1.0,
               label=rf"1D nominal {teff_nominal:.0f} K ($\pm 1\%$)")
    ax.plot(tt, teff_arr, color=th["teff_c"], lw=1.7, label=r"$T_\mathrm{eff}$ (emergent flux)")
    if len(tt):
        ax.scatter([tt[-1]], [teff_arr[-1]], color=th["teff_c"], s=26, zorder=5)
    ax.set_ylabel(r"$T_\mathrm{eff}$ [K]")
    ax.set_title("Effective temperature", fontsize=11.5, pad=7)
    _time_axis(ax, t_unit, dark=True)
    ax.legend(fontsize=LEGEND_SIZE, loc="best", frameon=True, framealpha=0.88)

    ax = a_vel
    vrms_k = np.asarray(hist["vrms"], dtype=np.float64) / 1e5
    vz_rms_k = np.asarray(hist["vz_rms_surf"], dtype=np.float64) / 1e5
    if win:
        ax.axvspan(*win, color=th["nom_c"], alpha=0.09)
    ax.plot(tt, vz_rms_k, color=th["vz_c"], lw=1.7, label=r"$v_{z,\mathrm{rms}}$ at $z=0$")
    ax.fill_between(tt, 0.0, vz_rms_k, color=th["vz_c"], alpha=0.10)
    ax.plot(tt, vrms_k, color=th["vrms_c"], lw=1.7, label=r"$v_\mathrm{rms}$ (whole box)")
    ax.fill_between(tt, 0.0, vrms_k, color=th["vrms_c"], alpha=0.10)
    if len(tt):
        ax.scatter([tt[-1], tt[-1]], [vz_rms_k[-1], vrms_k[-1]], color=[th["vz_c"], th["vrms_c"]], s=26, zorder=5)
    ax.set_ylim(bottom=0.0)
    ax.set_ylabel(r"Velocity [km s$^{-1}$]")
    ax.set_title("Convective velocities", fontsize=11.5, pad=7)
    _time_axis(ax, t_unit, dark=True)
    ax.legend(fontsize=LEGEND_SIZE, loc="best", frameon=True, framealpha=0.88)

    _title(fig, title, t, t_unit_s, t_unit, float(teff_arr[-1]) if len(teff_arr) else float("nan"),
           teff_nominal, subtitle, dark=True)
    _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
    plt.close(fig)


def _render_frame_global(path: str, t: float, c_r1: np.ndarray, I_z: np.ndarray, T_xz: np.ndarray,
                        vx_xz: np.ndarray, vz_xz: np.ndarray, vr_xz: np.ndarray, hist: Dict[str, List[float]],
                        teff_nominal: float, title: str, width_px: int = 1600, height_px: int = 900,
                        t_unit_s: float = 86400.0, t_unit: str = "d", subtitle: str = "",
                        show_arrows: bool = True) -> None:
    """Frame of the star-in-a-box model, same arrangement as the box-in-star frame: left the star seen along z
    (emergent intensity) and the radial velocity in the slice y = 0; centre (full height) T and velocity in that
    slice; right Teff(t), and L/L_1D and R/R1 versus time. The centre column is as wide as the square map is
    tall. c_r1: cell-centre coordinates in units of R1; slices are indexed [x, z]."""
    th = _DARK_THEME
    fig, dpi = _canvas(width_px, height_px, facecolor=th["bg"])
    # fixed panel positions [inch]: maps 2.65 x 2.65 at the left, the slice 4.8 x 4.8 in the centre, plots at the right
    a_I, a_v = _axes(fig, 0.8, 4.6, 2.65, 2.65), _axes(fig, 0.8, 0.6, 2.65, 2.65)
    a_T = _axes(fig, 5.75, 1.6, 4.8, 4.8)
    a_te, a_L = _axes(fig, 12.6, 4.6, 3.2, 2.3), _axes(fig, 12.6, 0.6, 3.2, 2.6)
    top = fig
    h = 0.5 * (c_r1[1] - c_r1[0])
    ext = [c_r1[0] - h, c_r1[-1] + h, c_r1[0] - h, c_r1[-1] + h]
    circ = lambda ax: ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color=th["tau_c"], lw=0.9, ls="--", alpha=0.85))

    ax = a_I
    I_rel = I_z / max(float(np.max(I_z)), 1e-300)
    im = ax.imshow(I_rel.T, origin="lower", extent=ext, cmap="afmhot", interpolation="bicubic", vmin=0.0, vmax=1.0)
    circ(ax)
    ax.set_title("Emergent intensity, seen along $z$", fontsize=11.5, pad=7)
    ax.set_xlabel("$x$ [$R_1$]"); ax.set_ylabel("$y$ [$R_1$]")
    _colorbar(top, im, ax, r"$I / I_\mathrm{max}$", spine_c=th["spine_c"], fg=th["fg"])

    ax = a_T
    T_pos = np.maximum(np.asarray(T_xz, dtype=np.float64), 1.0)
    im = ax.imshow(np.log10(T_pos).T, origin="lower", extent=ext, cmap="magma", interpolation="bicubic")
    if show_arrows:
        st = max(1, len(c_r1) // 20)
        spd_xz = np.hypot(vx_xz, vz_xz)
        if np.any(np.isfinite(spd_xz)) and float(np.nanmax(spd_xz)) > 1e-6:
            ax.quiver(c_r1[::st], c_r1[::st], vx_xz[::st, ::st].T / 1e5, vz_xz[::st, ::st].T / 1e5,
                      color=(1.0, 1.0, 1.0, 0.85),
                      scale=40 * max(float(np.nanpercentile(spd_xz, 95)) / 1e5, 1.0), width=0.003)
    circ(ax)
    tg_head = "Temperature and velocity, slice $y = 0$" if show_arrows else "Temperature, slice $y = 0$"
    ax.set_title(tg_head + "\n(dashed: $R_1$ of the 1D model)", fontsize=11.5, pad=7)
    ax.set_xlabel("$x$ [$R_1$]"); ax.set_ylabel("$z$ [$R_1$]")
    _colorbar(top, im, ax, r"$\log_{10}\,T$ [K]", spine_c=th["spine_c"], fg=th["fg"])

    ax = a_v
    vr_k = np.asarray(vr_xz, dtype=np.float64) / 1e5
    lim = max(float(np.percentile(np.abs(vr_k), 99)), 0.1)
    im = ax.imshow(vr_k.T, origin="lower", extent=ext, cmap="RdBu_r",
                   interpolation="bicubic", vmin=-lim, vmax=lim)
    circ(ax)
    ax.set_title("Radial velocity, slice $y = 0$\n(red = outward)", fontsize=11.5, pad=7)
    ax.set_xlabel("$x$ [$R_1$]"); ax.set_ylabel("$z$ [$R_1$]")
    _colorbar(top, im, ax, r"$v_r$ [km s$^{-1}$]", spine_c=th["spine_c"], fg=th["fg"])

    tt = np.asarray(hist["t"], dtype=np.float64) / t_unit_s
    # legends above the plots (they replace the panel titles), so they never cover the curves
    leg = dict(fontsize=LEGEND_SIZE, loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.1), ncol=2, mode="expand",
               borderaxespad=0.0, frameon=False, handlelength=1.5)
    ax = a_te
    teff_arr = np.asarray(hist["teff"], dtype=np.float64)
    ax.plot(tt, teff_arr, color=th["teff_c"], lw=1.6, label=r"$T_\mathrm{eff}$ ($R^*$)")
    if "teff_c" in hist:
        ax.plot(tt, hist["teff_c"], color="#C084FC", lw=1.3, label=r"$T_{\mathrm{eff},c}$ ($R_c$)")
    ax.axhline(teff_nominal, color=th["nom_c"], ls="--", lw=1.0, label=f"1D: {teff_nominal:.0f} K")
    ax.set_ylabel(r"$T_\mathrm{eff}$ [K]")
    _time_axis(ax, t_unit, dark=True)
    ax.legend(**leg)

    ax = a_L
    ax.plot(tt, hist["L_ratio"], color=th["accent_c"], lw=1.6, label=r"$L / L_\mathrm{1D}$")
    if "Lcore_ratio" in hist:
        ax.plot(tt, hist["Lcore_ratio"], color=th["vz_c"], lw=1.0, alpha=0.8, label=r"$L_\mathrm{core} / L_\mathrm{1D}$")
    ax.plot(tt, hist["R_ratio"], color=th["vrms_c"], lw=1.6, label=r"$R^* / R_1$")
    if "Rc_ratio" in hist:
        ax.plot(tt, hist["Rc_ratio"], color="#C084FC", lw=1.3, label=r"$R_c / R_1$")
    ax.axhline(1.0, color=th["nom_c"], ls="--", lw=1.0)
    ax.set_ylabel(r"$L / L_\mathrm{1D}$,  $R / R_1$")
    _time_axis(ax, t_unit, dark=True)
    ax.legend(**leg)

    _title(fig, title, t, t_unit_s, t_unit, float(teff_arr[-1]) if len(teff_arr) else float("nan"),
           teff_nominal, subtitle, dark=True)
    _save_png(fig, path, dpi=dpi, facecolor=th["bg"])
    plt.close(fig)


def render_frame(*args, **kwargs) -> None:
    """Box-in-a-star frame (_render_frame) in Observatory Dark theme."""
    with plt.rc_context(_rc_theme(dark=True, font_size=FONT_SIZE)):
        _render_frame(*args, **kwargs)


def render_frame_global(*args, **kwargs) -> None:
    """Star-in-a-box frame (_render_frame_global) in Observatory Dark theme."""
    with plt.rc_context(_rc_theme(dark=True, font_size=FONT_SIZE)):
        _render_frame_global(*args, **kwargs)


class FrameWriter:
    """Draws PNG frames in background worker processes so that the simulation does not wait for matplotlib.

    ``workers`` = number of processes (0 = draw in the calling process). At most 4 frames per worker are queued;
    if drawing falls further behind, ``submit`` waits for the oldest frame (bounded memory). If a worker fails,
    that frame is redrawn in the calling process and all later frames are drawn there too.
    Frame data are plain NumPy arrays (copied at submission), so the workers never touch the GPU.
    """

    def __init__(self, workers: int = 2, render=None, videos: "Optional[VideoStreams]" = None):
        self.render = render_frame if render is None else render   # top-level function (picklable)
        self.workers = max(int(workers), 0)
        self.videos = videos           # streaming video encoders (VideoStreams): finished frames go there in order
        self._pool = None
        self._pending = deque()
        if self.workers > 0:
            try:
                import multiprocessing as mp
                from concurrent.futures import ProcessPoolExecutor

                self._pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context("spawn"))
            except Exception as exc:  # e.g. no multiprocessing support in this environment
                print(f"[3D] Background frame drawing unavailable ({exc}); drawing frames in the main process")
                self._pool = None

    @property
    def background(self) -> bool:
        return self._pool is not None

    def submit(self, path: str, *args, **kwargs) -> None:
        self.submit_with(self.render, path, *args, **kwargs)

    def submit_with(self, render, path: str, *args, **kwargs) -> None:
        """Draw path with the top-level function render (e.g. the relaxation pages, relax.render_relax_page)."""
        if self._pool is None:
            render(path, *args, **kwargs)
            self._emit(path)
            return
        self._collect_done()                       # frames finished meanwhile go to the videos right away
        while len(self._pending) >= 4 * self.workers:
            self._collect_oldest()
            if self._pool is None:
                render(path, *args, **kwargs)
                self._emit(path)
                return
        try:
            fut = self._pool.submit(render, path, *args, **kwargs)
        except Exception as exc:  # pool broken (e.g. a worker could not start)
            print(f"[3D] Background frame drawing stopped ({exc!r}); drawing frames in the main process")
            self._fallback()
            render(path, *args, **kwargs)
            self._emit(path)
            return
        self._pending.append((fut, render, path, args, kwargs))

    def _emit(self, path: str) -> None:
        if self.videos is not None:
            self.videos.add(path)

    def _collect_done(self) -> None:
        """Collect the finished frames at the head of the queue (submission order; never waits)."""
        while self._pending and self._pool is not None and self._pending[0][0].done():
            self._collect_oldest()

    def _collect_oldest(self) -> None:
        fut, render, path, args, kwargs = self._pending.popleft()
        try:
            fut.result()
        except Exception as exc:
            print(f"[3D] Background drawing of {os.path.basename(path)} failed ({exc!r}); "
                  "drawing this and all later frames in the main process")
            render(path, *args, **kwargs)          # this frame first: the videos take the frames in order
            self._emit(path)
            self._fallback()
            return
        self._emit(path)

    def _fallback(self) -> None:
        """Stop the pool; draw every still-queued frame in the calling process."""
        pool, self._pool = self._pool, None
        queued = list(self._pending)
        self._pending.clear()
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        for fut, render, path, args, kwargs in queued:
            ok = False
            if fut.done() and not fut.cancelled():
                try:
                    fut.result()
                    ok = True
                except Exception:
                    ok = False
            if not ok:
                render(path, *args, **kwargs)
            self._emit(path)

    def close(self, wait: bool = True) -> None:
        """Wait for all queued frames (wait=True) or drop them (wait=False, e.g. after an error)."""
        if self._pool is None:
            return
        try:
            if wait:
                while self._pending and self._pool is not None:
                    self._collect_oldest()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=wait, cancel_futures=not wait)
                self._pool = None
            self._pending.clear()


VIDEO_PART_DIR = "video_parts"


class VideoStreams:
    """Encodes the frames into their MP4 videos while the run goes on, instead of all at the end.

    One ffmpeg process per video stays open; a background thread decodes every finished frame (FrameWriter, in
    order; PIL, ~30 ms at 1920 x 1080, mostly outside the GIL: +4% on a pure-Python main thread even when it never
    pauses) and pipes the raw pixels to it (H.264, libx264 preset medium, crf, look-ahead 10 frames). Each run
    session writes its own fragmented MP4 part, video_parts/<video>.partNNN.mp4, playable while it grows; frames
    show up ~14 frames late (the encoder's look-ahead and B-frames; piping the PNG files themselves delayed them by
    ~30 frames, ffmpeg's PNG parsing; -tune zerolatency: 2 frames but 38% larger files). close() joins the parts
    of all sessions (a restart adds a part) into the final <video>.mp4 without re-encoding. The ffmpeg processes
    use ~25 ms of CPU per frame and video, which the GPU-bound simulation does not wait for (rebuilding every
    video after every frame grows with the square of the number of frames and cannot keep up).

    videos: frame-name prefix (the part of the PNG name before _NNNNN.png: 'frame', 'relax1', 'tomo', ...) ->
    path of the final MP4. Frames with other prefixes are ignored.
    """

    def __init__(self, out_dir: str, videos: Dict[str, str], fps: int, crf: int, threads: int = 2):
        import imageio_ffmpeg

        self.exe = imageio_ffmpeg.get_ffmpeg_exe()
        self.videos = dict(videos)
        self.part_dir = os.path.join(out_dir, VIDEO_PART_DIR)
        os.makedirs(self.part_dir, exist_ok=True)
        self.fps, self.crf, self.threads = int(fps), int(crf), int(threads)
        self.n_frames: Dict[str, int] = {}
        self._sent: Dict[str, List[str]] = {}     # PNG files streamed in this session, per video
        self._procs: Dict[str, tuple] = {}
        self._failed: Dict[str, str] = {}
        self._q: "queue.Queue" = queue.Queue()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="video-streams", daemon=True)
        self._thread.start()

    @staticmethod
    def _stem(mp4_path: str) -> str:
        return os.path.splitext(os.path.basename(mp4_path))[0]

    def parts(self, prefix: str) -> List[str]:
        return sorted(glob.glob(os.path.join(self.part_dir, glob.escape(self._stem(self.videos[prefix]))
                                             + ".part[0-9][0-9][0-9].mp4")))

    def add(self, path: str) -> None:
        m = re.fullmatch(r"(.+)_(\d+)\.png", os.path.basename(path))
        if m and m.group(1) in self.videos:
            self._q.put((m.group(1), path))

    def _open(self, prefix: str, w: int, h: int):
        part = os.path.join(self.part_dir, f"{self._stem(self.videos[prefix])}.part{len(self.parts(prefix)) + 1:03d}.mp4")
        # output: one fragment per frame, written at once; x264 look-ahead 10 frames (default 40)
        cmd = [self.exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-framerate", str(self.fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(self.crf), "-pix_fmt", "yuv420p",
               "-threads", str(self.threads), "-x264-params", "rc-lookahead=10:sync-lookahead=0",
               "-flush_packets", "1", "-movflags", "+frag_every_frame+empty_moov+default_base_moof", part]
        log = open(part + ".log", "wb")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log, creationflags=flags)
        self._procs[prefix] = (proc, part, log, (w, h))
        return proc

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            prefix, path = item
            if prefix in self._failed:
                continue
            try:
                from PIL import Image

                with Image.open(path) as im:
                    rgb = im.convert("RGB")
                size = rgb.size
                if prefix not in self._procs:
                    if size[0] % 2 or size[1] % 2:
                        raise ValueError(f"frame size {size[0]}x{size[1]} must be even for H.264")
                    self._open(prefix, *size)
                proc, _, _, size0 = self._procs[prefix]
                if size != size0:                    # e.g. a frame size changed by hand: as make_video, skip it
                    continue
                proc.stdin.write(rgb.tobytes())
                proc.stdin.flush()
                self.n_frames[prefix] = self.n_frames.get(prefix, 0) + 1
                self._sent.setdefault(prefix, []).append(os.path.abspath(path))
            except Exception as exc:                 # ffmpeg gone, file missing, ...: the end of the run re-encodes
                self._failed[prefix] = repr(exc)
                print(f"[3D] Streaming video {os.path.basename(self.videos[prefix])} stopped ({exc!r}); it will be "
                      "made from the PNG frames at the end", flush=True)
                if prefix in self._procs:
                    try:
                        self._procs[prefix][0].kill()
                    except Exception:
                        pass

    def close(self, finalize: bool = True) -> Dict[str, str]:
        """Finish this session's parts; finalize: join all parts of every video into its final MP4.
        Returns {prefix: final MP4 path} for the videos that were made ('' where streaming failed: re-encode)."""
        if self._closed:
            return {}
        self._closed = True
        self._q.put(None)
        self._thread.join()
        for prefix, (proc, part, log, _) in self._procs.items():
            try:
                proc.stdin.close()
            except Exception:
                pass
            try:
                rc = proc.wait(timeout=900)
            except Exception:
                proc.kill()
                rc = -1
            log.close()
            if rc != 0 and prefix not in self._failed:
                self._failed[prefix] = f"ffmpeg exit code {rc}"
            if rc == 0:                              # the frames this part holds (checked when the parts are joined)
                with open(part + ".frames", "w", encoding="utf-8") as fh:
                    fh.write("\n".join(self._sent.get(prefix, [])) + "\n")
            if os.path.isfile(part + ".log") and os.path.getsize(part + ".log") == 0:
                os.remove(part + ".log")
        if not finalize:
            return {}
        out = {}
        for prefix, final in self.videos.items():
            parts = self.parts(prefix)
            if prefix in self._failed or not parts or not self._parts_match_frames(prefix, parts):
                out[prefix] = ""
                continue
            out[prefix] = self._join(parts, final)
        return out

    def _parts_match_frames(self, prefix: str, parts: List[str]) -> bool:
        """True when the parts hold exactly the PNG frames of this video now on disk, in order (not so after a
        session was stopped without finishing its part, or frames were deleted or redrawn between sessions: the
        video is then encoded from the PNG frames)."""
        held = []
        for p in parts:
            if not os.path.isfile(p + ".frames"):
                return False
            with open(p + ".frames", encoding="utf-8") as fh:
                held += [ln.strip() for ln in fh if ln.strip()]
        if not held:
            return False
        on_disk = sorted(glob.glob(os.path.join(glob.escape(os.path.dirname(held[0])), f"{prefix}_*.png")))
        return [os.path.normcase(os.path.abspath(f)) for f in on_disk] == [os.path.normcase(f) for f in held]

    def _join(self, parts: List[str], final: str) -> str:
        lst = final + ".parts.txt"
        tmp = final + ".tmp.mp4"
        with open(lst, "w", encoding="utf-8") as fh:
            for p in parts:
                fh.write("file '" + os.path.abspath(p).replace("\\", "/").replace("'", "'\\''") + "'\n")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        cmd = [self.exe, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
               "-movflags", "+faststart", tmp]
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=flags)
        os.remove(lst)
        if r.returncode != 0 or not os.path.isfile(tmp):
            print(f"[3D] Joining the video parts of {os.path.basename(final)} failed "
                  f"({r.stderr.decode(errors='replace').strip()[:200]}); it will be made from the PNG frames")
            if os.path.isfile(tmp):
                os.remove(tmp)
            return ""
        os.replace(tmp, final)
        return final


# extra diagnostic movies (viz_extra.py): (summary key, video/dir stem -> png_<stem>/, frame-name prefix)
EXTRA_VIDEOS = (
    ("tomography", "tomography", "tomo"),
    ("cutaway3d", "cutaway3d", "cube"),
    ("hovmoller", "hovmoller", "hov"),
    ("T_tau_phase", "T_tau_phase", "phase"),
    ("limb_darkening", "limb_darkening", "clv"),
    ("shocks_vorticity", "shocks_vorticity", "shk"),
    ("power_spectrum", "power_spectrum", "pwr"),
    ("radiative_engine", "radiative_engine", "rad"),
    ("convection_budget", "convection_budget", "conv"),
    ("spectral_line", "spectral_line", "spec"),
    ("plume_3d", "plume_3d", "plume"),
    ("isotherms_3d", "isotherms_3d", "iso"),
    ("waves_stability", "waves_stability", "waves"),
    ("granule_census", "granule_census", "gran"),
    ("multi_wavelength", "multi_wavelength", "mwl"),
    ("mlt_thermo", "mlt_thermo", "mlt"),
    ("temperature_slice", "temperature_slice", "tslice"),
)
GLOBAL_EXTRA_KEYS = ("tomography", "cutaway3d", "hovmoller", "T_tau_phase")


def extra_video_dirs(out: str) -> Dict[str, str]:
    """Per-visualization PNG directory for each extra diagnostic movie: {key: <out>/png_<stem>}."""
    return {key: os.path.join(out, f"png_{stem}") for key, stem, _ in EXTRA_VIDEOS}


def relax_video_dirs(out: str, n_pages: int = 3) -> Dict[int, str]:
    """Per-page PNG directory for each relaxation diagnostic page: {p: <out>/png_relax<p>}."""
    return {p: os.path.join(out, f"png_relax{p}") for p in range(1, n_pages + 1)}


def video_streams(cfg, out: str, relax_pages: int, extra: bool = True,
                  extra_keys: Optional[Sequence[str]] = None):
    """Streaming video encoders (cfg.video_streaming) for the frames, the relaxation pages and the extra movies that
    are drawn (cfg.plots, the strides), or None (off, nothing to encode, or ffmpeg not available: the videos are then
    encoded from the PNG frames at the end)."""
    if not getattr(cfg, "video_streaming", True):
        return None
    on = getattr(cfg, "plot_on", lambda name: True)
    names = {"frame": os.path.join(out, f"{cfg.run_name}.mp4")} if on("frames") else {}
    if int(getattr(cfg, "relax_frame_stride", 1)) > 0:
        names.update({f"relax{p}": os.path.join(out, f"{cfg.run_name}_relax{p}.mp4")
                      for p in range(1, relax_pages + 1) if on(f"relax{p}")})
    if extra:
        allowed = None if extra_keys is None else set(extra_keys)
        names.update({pre: os.path.join(out, f"{cfg.run_name}_{stem}.mp4") for key, stem, pre in EXTRA_VIDEOS
                      if on(key) and (allowed is None or key in allowed)})
    if not names:
        return None
    try:
        vs = VideoStreams(out, names, cfg.video_fps, cfg.video_crf)
    except Exception as exc:
        print(f"[3D] Streaming video encoding unavailable ({exc!r}); the videos are made at the end of the run")
        return None
    print(f"[3D] Videos encoded during the run ({len(names)} stream{'' if len(names) == 1 else 's'}; growing parts in "
          f"{os.path.join(out, VIDEO_PART_DIR)}, joined into the final MP4s at the end)")
    return vs


def finish_video(streamed: dict, prefix: str, png_dir: str, mp4: str, fps: int, crf: int, pattern: str) -> str:
    """The streamed video of prefix, or (streaming off or failed) the video encoded now from the PNG frames; '' if
    that fails too (e.g. imageio-ffmpeg not installed): the run still writes its summary and 1D files (until
    2026-12-21 the error ended the run there)."""
    if streamed.get(prefix):
        return streamed[prefix]
    try:
        return make_video(png_dir, mp4, fps, crf, pattern=pattern)
    except Exception as exc:
        print(f"[3D] WARNING: the video {os.path.basename(mp4)} could not be made ({type(exc).__name__}: {exc}); "
              "the PNG frames are kept (pip install imageio-ffmpeg)", flush=True)
        return ""


def make_video(png_dir: str, mp4_path: str, fps: int = 12, crf: int = 20, pattern: str = "frame_*.png") -> str:
    """Assemble the PNGs matching pattern (default frame_*.png) in png_dir into an H.264 MP4 at the frames' own size (ffmpeg from imageio-ffmpeg).

    crf: H.264 constant rate factor (0 lossless ... 51 worst; 18 ~ visually lossless, 23 = ffmpeg default).
    Frames whose size differs from the first one (e.g. after a restart with another frame size) are skipped.
    """
    import imageio.v2 as imageio

    frames = sorted(glob.glob(os.path.join(png_dir, pattern)))
    if not frames:
        return ""
    first = imageio.imread(frames[0])
    h, w0 = first.shape[:2]
    if h % 2 or w0 % 2:
        raise ValueError(f"frame size {w0}x{h} must be even for H.264")
    import time

    t0 = time.time()
    print(f"[3D] Making the video: {len(frames)} frames of {w0}x{h} px at {int(fps)} fps "
          f"({len(frames) / max(int(fps), 1):.1f} s long, H.264 crf {int(crf)}) -> {mp4_path}", flush=True)
    tmp = mp4_path + ".tmp.mp4"
    skipped = 0
    with imageio.get_writer(tmp, fps=int(fps), codec="libx264", quality=None, pixelformat="yuv420p",
                            macro_block_size=1, ffmpeg_params=["-crf", str(int(crf)), "-preset", "medium"]) as w:
        for f in frames:
            img = imageio.imread(f)
            if img.shape[:2] != (h, w0):
                skipped += 1
                continue
            w.append_data(img[:, :, :3])
    if skipped:
        print(f"[3D] make_video: skipped {skipped} frame(s) whose size differs from {w0}x{h}")
    os.replace(tmp, mp4_path)
    print(f"[3D] Video done in {time.time() - t0:.1f} s", flush=True)
    return mp4_path
