"""End-of-run plot: the 1D model's atmospheric structure with the averaged 3D model drawn over it.

The page copies page 1 of the 1D code's diagnostic PDF (sphera_plots.py, "Atmospheric Structure & Plane-Parallel /
Spherical Geometry"): eight panels against log10 tau_Ross: T, pressures, density, Rosseland opacity, column mass,
height (plane-parallel) or extension (spherical), effective gravity (plane-parallel) or radius (spherical), and the
electron density. On every panel the SPHERA 1D reference model of the run is drawn in the colours of the 1D page and
the 3D average of export1d.py (<3D> over surfaces of constant tau_Ross for a box in a star, shell average for a star
in a box, over the snapshots of the Teff averaging window) in black. The x axis spans the log tau_Ross range of the
1D model only; the 3D curves are cut to it (and never drawn below log tau_Ross = 9).

Notes on the 3D curves:
* P_gas, rho, T come from the average; P_e, P_nuc and n_e from the 1D code's EOS at the averaged (T, P_gas).
* The 3D code has no radiation pressure: instead of P_rad the pressure panel shows the 3D turbulent pressure
  <rho v_z^2> (radial velocity for a star in a box); the effective gravity of the 3D model is g(z) itself.
* The grey band around the 3D temperature is its rms spread (horizontal and over the snapshots).
* chi_Ross of the 3D model is the bin Rosseland mean calibrated on the 1D model (as in the exported 1D files).
* Heights are measured from the 3D model's own <tau_Ross> = 1 surface, as the 1D heights are from its own.

The 1D panels use the 1D model's own chi_Ross, RHOX, P_rad and g_rad when the reference model was computed after
these were added to its cache; for an older cached reference model they are derived (chi_Ross = dtau/(rho dz),
RHOX = column integral of rho from the top) or, for P_rad and g_rad, taken from the grey Eddington approximation
(marked "grey" in the legend).
"""

import math
import os
from typing import Optional

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R_SUN = 6.957e10
SIGMA_SB = 5.670374419e-5
C_LIGHT = 2.99792458e10
G_GRAV = 6.67430e-8
M_SUN = 1.989e33
COL_3D = "#1B2A4A"
COL_1D = "#D64541"
COL_ACC = "#2E86AB"
COL_TURB = "#148F77"
COL_RAD = "#94A3B8"
COL_PHOT = "#F6E05E"
LT_MAX = 9.0           # deepest log tau_Ross drawn for the 3D model (boxes end at ~ +7.5 ... +8.3)


def _val_at_tau(lt, y, target: float = 0.0) -> float:
    """Linearly interpolate y(lt) at target log tau_Ross (nan if outside range or insufficient finite points)."""
    lt_a = np.asarray(lt, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(lt_a) & np.isfinite(y_a)
    if np.count_nonzero(ok) < 2:
        return float("nan")
    lt_o, y_o = lt_a[ok], y_a[ok]
    order = np.argsort(lt_o)
    lt_o, y_o = lt_o[order], y_o[order]
    if target < lt_o[0] or target > lt_o[-1]:
        return float("nan")
    return float(np.interp(target, lt_o, y_o))


def _log(a, floor=1e-30):
    a = np.asarray(a, dtype=np.float64)
    out = np.full_like(a, np.nan)
    ok = np.isfinite(a) & (a > floor)
    out[ok] = np.log10(a[ok])
    return out


def _eos_profiles(eos, T, P):
    """P_e, n_e, P_nuc [cgs] of the 1D code's EOS along (T, P_gas) (solved from the top down, warm-started)."""
    n = len(T)
    pe, ne, pn = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    eos._warm_x = eos._warm_T = eos._warm_P = None
    for k in range(n):
        try:
            st = eos.solve(float(T[k]), float(P[k]), with_thermo=False, _warn=False)
            if not st.converged:
                eos._warm_x = eos._warm_T = eos._warm_P = None
                st = eos.solve(float(T[k]), float(P[k]), with_thermo=False, x_init=None, _warn=False)
            pe[k], ne[k], pn[k] = st.P_e, st.n_e, st.P_nuc
        except Exception:                                  # leave a gap rather than lose the plot
            eos._warm_x = eos._warm_T = eos._warm_P = None
    return pe, ne, pn


def _ref_1d(ref, eos):
    """The 1D reference model as plotted on page 1 of the 1D PDF, top first."""
    o = np.argsort(np.asarray(ref.log_tau_ross))
    g = lambda a: None if a is None else np.asarray(a, dtype=np.float64)[o]   # noqa: E731
    lt, z, T, P, rho = (g(a) for a in (ref.log_tau_ross, ref.z, ref.T, ref.P_gas, ref.rho))
    tau = 10.0 ** lt
    out = {"lt": lt, "z": z, "T": T, "P": P, "rho": rho, "r": ref.R1 + z, "grey": False}
    # legacy fallback chi = tau |d ln tau / dz| / rho (dtau/dz on a grid where tau spans decades was inaccurate)
    out["chi"] = g(ref.chi_ross) if getattr(ref, "chi_ross", None) is not None else \
        tau * np.abs(np.gradient(np.log(tau), z)) / rho
    if getattr(ref, "rhox", None) is not None:
        out["rhox"] = g(ref.rhox)
    else:                                                 # column mass from the top (top layer: P / g)
        dz = np.abs(np.diff(z))
        out["rhox"] = P[0] / 10.0 ** ref.logg + np.concatenate([[0.0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * dz)])
    F = SIGMA_SB * ref.teff ** 4
    if getattr(ref, "P_rad", None) is not None and getattr(ref, "g_rad", None) is not None:
        out["P_rad"], out["g_rad"] = g(ref.P_rad), g(ref.g_rad)
    else:                                                 # grey Eddington (as in the exported 1D files)
        out["P_rad"], out["g_rad"], out["grey"] = F / C_LIGHT * (tau + 2.0 / 3.0), out["chi"] * F / C_LIGHT, True
    out["P_e"], out["n_e"], out["P_nuc"] = _eos_profiles(eos, T, P)
    pp = getattr(ref, "plane_parallel", None)
    if pp is None:                                        # the 1D code's automatic choice (sphera/convection_hse.py)
        from sphera.convection_hse import resolve_geometry
        pp = resolve_geometry("auto", ref.logg)
    out["pp"] = bool(pp)
    return out


def plot_structure_comparison(path: str, cfg, ref, avg: dict, eos, teff_3d: float, teff_3d_std: float,
                              model: str = "box-in-star", subtitle: str = "") -> str:
    """Write the comparison PNG to ``path`` and return the path.

    ref: the run's ReferenceModel (opacity_bins.py); avg: the "_avg" dict of export1d.export_box / export_global
    (log tau grid lt, T, T_sd, P, rho, kap, P_turb, r_abs, R_tau1, g, n_snap, t_window)."""
    one = _ref_1d(ref, eos)
    pp = one["pp"]
    lt_avg = np.asarray(avg["lt"], dtype=np.float64)
    lo, hi = float(np.nanmin(one["lt"])), float(np.nanmax(one["lt"]))
    sel = (lt_avg >= lo) & (lt_avg <= min(hi, LT_MAX))      # only the log tau range of the 1D model
    avg = {k: (np.asarray(v)[sel] if isinstance(v, np.ndarray) and v.shape == sel.shape else v)
           for k, v in avg.items()}
    lt3 = np.asarray(avg["lt"], dtype=np.float64)
    T3, P3, rho3 = (np.asarray(avg[k], dtype=np.float64) for k in ("T", "P", "rho"))
    pe3, ne3, pn3 = _eos_profiles(eos, T3, P3)
    g3 = np.asarray(avg["g"], dtype=np.float64)
    r3, R3 = np.asarray(avg["r_abs"], dtype=np.float64), float(avg["R_tau1"])
    # hydrostatic column mass of the average, int d(P + P_turb) / g(r) (the 3D hydrodynamics has no radiation
    # pressure); until 2026-12-21 (P + P_turb) / g(r) with the local g, ~15-30% too small in extended stars, where g
    # falls outwards
    from .export1d import column_mass
    from .viz import _save_png
    rhox3 = column_mass(10.0 ** lt3, P3 + np.asarray(avg["P_turb"], dtype=np.float64), g3,
                        np.asarray(avg["kap"], dtype=np.float64))

    rc = {
        "font.size": 10.5,
        "axes.facecolor": "#FAFBFD",
        "figure.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "text.color": "#1A202C",
        "axes.labelcolor": "#1A202C",
        "axes.edgecolor": "#A0AEC0",
        "xtick.color": "#1A202C",
        "ytick.color": "#1A202C",
    }
    sub_lines = [s for s in subtitle.split("\n")[:2] if s]
    top_adj = 0.775 if len(sub_lines) >= 2 else (0.798 if sub_lines else 0.818)
    leg_y = 0.840 if len(sub_lines) >= 2 else (0.863 if sub_lines else 0.883)

    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 4, figsize=(16.0, 9.6), sharex=True, facecolor="#FFFFFF")
        fig.subplots_adjust(left=0.055, right=0.98, bottom=0.072, top=top_adj, wspace=0.28, hspace=0.23)
        ax = axes.ravel()
        x1 = one["lt"]

        def style_ax(a, title, ylabel, badge=None):
            a.axvspan(-1.0, 0.5, color=COL_PHOT, alpha=0.14, zorder=0)
            a.axvline(0.0, color="#64748B", ls=":", lw=0.85, zorder=1)
            a.set_title(title, fontsize=11.5, fontweight="bold", pad=6)
            a.set_ylabel(ylabel)
            a.grid(color="#DCE2EC", lw=0.6)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
            if badge:
                a.text(0.04, 0.94, badge, transform=a.transAxes, ha="left", va="top", fontsize=8.6,
                       color=COL_3D,
                       bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#CBD5E0", lw=0.7, alpha=0.92))

        def _delta_log_badge(y3, y1, sym, floor=1e-30):
            v3, v1 = _val_at_tau(lt3, y3, 0.0), _val_at_tau(x1, y1, 0.0)
            if math.isfinite(v3) and math.isfinite(v1) and v3 > floor and v1 > floor:
                return rf"$\Delta\log {sym}(\tau=1) = {math.log10(v3 / v1):+.3f}$"
            return None

        # 0: Temperature
        T_sd = np.asarray(avg["T_sd"], dtype=np.float64)
        ax[0].fill_between(lt3, T3 - T_sd, T3 + T_sd, color=COL_3D, alpha=0.15, lw=0,
                           label=r"$\langle\mathrm{3D}\rangle \pm \mathrm{rms}$")
        ax[0].plot(x1, one["T"], color=COL_1D, ls="--", lw=1.8, label="1D SPHERA")
        ax[0].plot(lt3, T3, color=COL_3D, lw=2.0, label=r"$\langle\mathrm{3D}\rangle$")
        dT1 = _val_at_tau(lt3, T3, 0.0) - _val_at_tau(x1, one["T"], 0.0)
        b_T = rf"$\Delta T(\tau=1) = {dT1:+.0f}$ K" if math.isfinite(dT1) else None
        style_ax(ax[0], "Temperature", "$T$ [K]", badge=b_T)
        ax[0].legend(fontsize=8.3, loc="lower right", frameon=True, facecolor="#FFFFFF",
                     edgecolor="#CBD5E0", framealpha=0.92)

        # 1: Pressures
        grey = " (grey)" if one["grey"] else ""
        ax[1].plot(x1, _log(one["P"]), color=COL_1D, ls="--", lw=1.8, label=r"$P_\mathrm{gas}$ (1D)")
        ax[1].plot(lt3, _log(P3), color=COL_3D, lw=2.0, label=r"$P_\mathrm{gas}$ (3D)")
        ax[1].plot(x1, _log(one["P_e"]), color=COL_1D, ls=":", lw=1.5, label=r"$P_e$ (1D)")
        ax[1].plot(lt3, _log(pe3), color=COL_ACC, lw=1.6, label=r"$P_e$ (3D)")
        ax[1].plot(x1, _log(one["P_rad"]), color=COL_RAD, ls=":", lw=1.3, label=r"$P_\mathrm{rad}$ (1D)" + grey)
        turb_lbl = (r"$P_\mathrm{turb}$ (3D)" if model == "box-in-star"
                    else r"$P_\mathrm{turb}$ (3D, $v_r$)")
        ax[1].plot(lt3, _log(avg["P_turb"]), color=COL_TURB, ls="-.", lw=1.5, label=turb_lbl)
        style_ax(ax[1], "Pressures", r"$\log_{10}\,P$ [dyn cm$^{-2}$]",
                 badge=_delta_log_badge(P3, one["P"], r"P_\mathrm{gas}"))
        ax[1].legend(fontsize=7.3, loc="lower right", ncol=2, frameon=True, facecolor="#FFFFFF",
                     edgecolor="#CBD5E0", framealpha=0.92)

        # 2: Mass Density
        ax[2].plot(x1, _log(one["rho"]), color=COL_1D, ls="--", lw=1.8)
        ax[2].plot(lt3, _log(rho3), color=COL_3D, lw=2.0)
        style_ax(ax[2], "Mass Density", r"$\log_{10}\,\rho$ [g cm$^{-3}$]",
                 badge=_delta_log_badge(rho3, one["rho"], r"\rho"))

        # 3: Rosseland Opacity
        ax[3].plot(x1, _log(one["chi"]), color=COL_1D, ls="--", lw=1.8)
        ax[3].plot(lt3, _log(avg["kap"]), color=COL_3D, lw=2.0)
        style_ax(ax[3], "Rosseland Opacity", r"$\log_{10}\,\kappa_\mathrm{Ross}$ [cm$^2$ g$^{-1}$]",
                 badge=_delta_log_badge(avg["kap"], one["chi"], r"\kappa"))

        # 4: Column Mass RHOX
        ax[4].plot(x1, _log(one["rhox"]), color=COL_1D, ls="--", lw=1.8)
        ax[4].plot(lt3, _log(rhox3), color=COL_3D, lw=2.0)
        style_ax(ax[4], "Column Mass RHOX", r"$\log_{10}\,\mathrm{RHOX}$ [g cm$^{-2}$]",
                 badge=_delta_log_badge(rhox3, one["rhox"], r"\mathrm{RHOX}"))

        # 5 & 6: Plane-parallel vs Spherical
        if pp:
            z1_km = one["z"] / 1.0e5
            z3_km = (r3 - R3) / 1.0e5
            ax[5].axhline(0.0, color="#64748B", lw=0.8, ls="--")
            ax[5].plot(x1, z1_km, color=COL_1D, ls="--", lw=1.8)
            ax[5].plot(lt3, z3_km, color=COL_3D, lw=2.0)
            b_z = None
            if len(lt3) and math.isfinite(lt3[0]):
                z1_sh = _val_at_tau(x1, z1_km, float(lt3[0]))
                if math.isfinite(z1_sh) and math.isfinite(z3_km[0]):
                    b_z = rf"$\Delta z(\log\tau={lt3[0]:.1f}) = {z3_km[0] - z1_sh:+.0f}$ km"
            style_ax(ax[5], r"Height above $\tau_\mathrm{Ross}=1$", "$z$ [km]", badge=b_z)

            # Panel 6: Temperature Residual <3D> - 1D (far more informative than ~constant log g_eff)
            T1_on_3 = np.interp(lt3, x1, one["T"])
            dT_prof = T3 - T1_on_3
            ax[6].axhline(0.0, color="#64748B", lw=0.9, ls="--")
            ax[6].fill_between(lt3, 0.0, dT_prof, where=dT_prof >= 0, color=COL_1D, alpha=0.22, interpolate=True)
            ax[6].fill_between(lt3, 0.0, dT_prof, where=dT_prof < 0, color=COL_ACC, alpha=0.22, interpolate=True)
            ax[6].plot(lt3, dT_prof, color=COL_3D, lw=1.9)
            ok_dT = np.isfinite(dT_prof)
            b_dT = rf"max $|\Delta T| = {float(np.max(np.abs(dT_prof[ok_dT]))):.0f}$ K" if np.any(ok_dT) else None
            style_ax(ax[6], r"Temperature Residual $\langle\mathrm{3D}\rangle - \mathrm{1D}$",
                     r"$\Delta T$ [K]", badge=b_dT)
        else:
            ext1 = one["z"] / ref.R1 * 100.0
            ext3 = (r3 - R3) / R3 * 100.0
            ax[5].axhline(0.0, color="#64748B", lw=0.8, ls="--")
            ax[5].plot(x1, ext1, color=COL_1D, ls="--", lw=1.8)
            ax[5].plot(lt3, ext3, color=COL_3D, lw=2.0)
            b_ext = None
            if len(lt3) and math.isfinite(lt3[0]):
                e1_sh = _val_at_tau(x1, ext1, float(lt3[0]))
                if math.isfinite(e1_sh) and math.isfinite(ext3[0]):
                    b_ext = rf"$\Delta\mathrm{{ext}}(\log\tau={lt3[0]:.1f}) = {ext3[0] - e1_sh:+.1f}\%$"
            style_ax(ax[5], r"Spherical Extension $(r - R_1)/R_1$", "Extension [%]", badge=b_ext)

            ax[6].plot(x1, one["r"] / R_SUN, color=COL_1D, ls="--", lw=1.8)
            ax[6].plot(lt3, r3 / R_SUN, color=COL_3D, lw=2.0)
            ax[6].axhline(ref.R1 / R_SUN, color=COL_1D, lw=0.8, ls=":", alpha=0.8, label=r"$R_1$ 1D ($\tau=1$)")
            if abs(R3 - ref.R1) > 1e-4 * ref.R1:
                ax[6].axhline(R3 / R_SUN, color=COL_3D, lw=0.8, ls=":", alpha=0.8, label=r"$R$ $\langle\mathrm{3D}\rangle$ ($\tau=1$)")
            dR_pct = (R3 / max(ref.R1, 1e-300) - 1.0) * 100.0
            b_R = rf"$\Delta R(\tau=1) = {dR_pct:+.1f}\%$" if math.isfinite(dR_pct) else None
            style_ax(ax[6], r"Radius $r(\tau_\mathrm{Ross})$", r"$r$ [$R_\odot$]", badge=b_R)
            ax[6].legend(fontsize=8.0, loc="best", frameon=True, facecolor="#FFFFFF",
                         edgecolor="#CBD5E0", framealpha=0.92)

        # 7: Electron Number Density
        ax[7].plot(x1, _log(one["n_e"], 0.0), color=COL_1D, ls="--", lw=1.8)
        ax[7].plot(lt3, _log(ne3, 0.0), color=COL_3D, lw=2.0)
        style_ax(ax[7], "Electron Number Density", r"$\log_{10}\,n_e$ [cm$^{-3}$]",
                 badge=_delta_log_badge(ne3, one["n_e"], "n_e", floor=0.0))

        for a in axes[1, :]:
            a.set_xlabel(r"$\log_{10}\,\tau_\mathrm{Ross}$")
        ax[0].set_xlim(lo - 0.1, hi + 0.1)                      # the 1D model's log tau range

        t0, t1 = avg.get("t_window", (math.nan, math.nan))
        unit, f = ("d", 86400.0) if t1 >= 2 * 86400.0 else ("h", 3600.0) if t1 >= 2 * 3600.0 else ("s", 1.0)
        how = (r"$\langle\mathrm{3D}\rangle$ (on $\tau_\mathrm{Ross}$ surfaces)" if model == "box-in-star"
               else r"$\langle\mathrm{3D}\rangle$ (shell average)")
        geo = "Plane-Parallel" if pp else "Spherical"

        handles = [
            plt.Line2D([], [], color=COL_1D, ls="--", lw=2.0, label="1D SPHERA"),
            plt.Line2D([], [], color=COL_3D, ls="-", lw=2.2, label=how),
            plt.Rectangle((0, 0), 1, 1, fc=COL_PHOT, alpha=0.25,
                          label=r"Photosphere ($-1 \leq \log_{10}\tau_\mathrm{Ross} \leq 0.5$)"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, leg_y),
                   ncol=3, frameon=True, facecolor="#FAFBFD", edgecolor="#CBD5E0", fontsize=9.8)

        fig.suptitle(f"{cfg.run_name}: Atmospheric Structure ({geo}) — 1D SPHERA vs. ⟨3D⟩ Average",
                     fontsize=15.0, fontweight="bold", y=0.985, color="#1A202C")
        info = (r"$\mathbf{T}_\mathbf{eff}$" + f"(3D) = {teff_3d:.1f} $\\pm$ {teff_3d_std:.1f} K  "
                f"(input {cfg.teff:.0f} K)   |   {avg['n_snap']} snapshot(s), "
                f"$t = {t0 / f:.4g}$–{t1 / f:.4g} {unit}")
        fig.text(0.5, 0.946, info, ha="center", va="top", fontsize=10.6, color="#1A202C")
        for k, s in enumerate(sub_lines):
            fig.text(0.5, 0.912 - k * 0.027, s, ha="center", va="top", fontsize=10.0, color="#4A5568")

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        _save_png(fig, path, dpi=150, facecolor="#FFFFFF")
        plt.close(fig)
    return path


def structure_plot(out_dir: str, cfg, ref, avg1d: dict, eos, teff_3d: float, teff_3d_std: float, model: str,
                   subtitle: str = "") -> Optional[str]:
    """Pop the averaged profiles from export1d's result and draw the comparison; returns the path or None (the
    reason is printed). Never raises: a finished run is never lost over this plot."""
    avg = avg1d.pop("_avg", None) if isinstance(avg1d, dict) else None
    if avg is None:                                       # export1d failed: its warning says why
        return None
    path = os.path.join(out_dir, f"{cfg.run_name}_structure_1d_vs_3d.png")
    try:
        plot_structure_comparison(path, cfg, ref, avg, eos, teff_3d, teff_3d_std, model, subtitle)
    except Exception as exc:
        print(f"[3D] WARNING: the 1D vs 3D structure plot could not be drawn ({type(exc).__name__}: {exc})")
        return None
    return path
