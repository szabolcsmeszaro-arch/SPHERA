"""Detailed multi-page diagnostic PDF generator for SPHERA model atmospheres."""

import math
import os
import re
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sphera.abundances import SOLAR_LOG_EPS  # noqa: E402
from sphera.constants import C2_CM_K, C_LIGHT, G_GRAV, H_PLANCK, K_BOLTZ, M_SUN, R_SUN, SIGMA_SB  # noqa: E402
from sphera.eos_chemistry import MOLECULE_SPECS  # noqa: E402
from sphera.solver import AtmosphereModel  # noqa: E402

_STAGE_RE = re.compile(r"\[Solver\]\s*===\s*([^:]+):")
_ITER_RE = re.compile(
    r"^\s*iter\s+(?P<stage_it>\d+):\s*"
    r"max\|div\|=\s*(?P<div>[+-]?\d+(?:\.\d+)?)%\s*"
    r"max\|flux\|=\s*(?P<flux>[+-]?\d+(?:\.\d+)?)%\s*"
    r"T_top=\s*(?P<t_top>[+-]?\d+(?:\.\d+)?)\s*K\s*"
    r"T\(tau=1\)=\s*(?P<t_tau1>[+-]?\d+(?:\.\d+)?)\s*K"
    r"(?:\s+z0/R1=\s*(?P<z0_r1>[+-]?\d+(?:\.\d+)?))?"
)
_REJECT_RE = re.compile(r"step rejected.*LM damp=(?P<damp>[0-9.eE+-]+)")

TOTAL_PAGES = 13

_LINE_STYLES: Tuple[str, ...] = ("-", "--", "-.", ":")


def _cycle_color_and_style(idx: int) -> Tuple[str, str]:
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [f"C{i}" for i in range(10)])
    n_colors = max(len(colors), 1)
    color = colors[idx % n_colors]
    ls = _LINE_STYLES[(idx // n_colors) % len(_LINE_STYLES)]
    return color, ls


def _safe_log10(arr: np.ndarray, floor: float = 1.0e-300) -> np.ndarray:
    return np.log10(np.maximum(np.asarray(arr, dtype=np.float64), floor))


def _safe_log10_masked(arr: np.ndarray, min_positive: float = 0.0) -> np.ndarray:
    """Return log10(arr) with non-finite or <= min_positive entries masked as NaN."""
    a = np.asarray(arr, dtype=np.float64)
    out = np.full_like(a, np.nan, dtype=np.float64)
    mask = np.isfinite(a) & (a > min_positive)
    if np.any(mask):
        out[mask] = np.log10(a[mask])
    return out


def _is_pp(model: AtmosphereModel) -> bool:
    return bool(getattr(model, "plane_parallel", False))


def _model_header(model: AtmosphereModel, title: str) -> str:
    ab = model.abund
    conv = "CONVERGED" if model.converged else "NOT CONVERGED"
    geom = (
        "plane-parallel"
        if _is_pp(model)
        else f"M={model.mass_msun:.2f} Msun, R1={model.R1 / R_SUN:.2f} Rsun"
    )
    return (
        f"{title}\n"
        f"Teff={model.teff:.0f} K, logg={model.logg:+.2f}, {geom} | [M/H]={ab.m_h:+.2f}, [a/M]={ab.alpha_m:+.2f}, "
        f"[C/M]={ab.c_m:+.2f}, [O/M]={ab.o_m:+.2f}, 12C/13C={ab.c12_c13:g}, 16O/18O={ab.o16_o18:g}, vmicro={model.vmicro_kms:.1f} km/s\n"
        f"{conv} (flux={model.max_flux_err_pct:.2f}%, div={model.max_div_err_pct:.2f}%, iters={model.n_iterations})"
    )


def _brightness_temp_k(
    wl_nm: np.ndarray,
    h_surf_lam: np.ndarray,
    r_surf_over_r1: float = 1.0,
) -> np.ndarray:
    """Invert Planck intensity B_lambda(T_b) = 4 * (r_0 / R_1)^2 * H_surf_lambda to get T_b [K].

    T_b is undefined (NaN, drawn as a gap) where the emergent flux is not positive, e.g. the
    ~1e-20 (inward-signed) flux in the Lyman-alpha core of cool stars.
    """
    wl_cm = np.maximum(np.asarray(wl_nm, dtype=np.float64) * 1.0e-7, 1.0e-12)
    h_equiv = 4.0 * (float(r_surf_over_r1) ** 2) * np.asarray(h_surf_lam, dtype=np.float64)
    b_equiv = np.where(h_equiv > 0.0, np.maximum(h_equiv, 1.0e-300), np.nan)
    two_hc2 = 2.0 * H_PLANCK * (C_LIGHT ** 2)
    # B_lambda = 2hc^2 / (lambda^5 * (exp(x) - 1))  =>  x = log(1 + (2hc^2 / lambda^5) / B_equiv)
    with np.errstate(over="ignore"):  # B_equiv below ~1e-290: ratio -> inf, x -> inf, T_b -> 0 K (as before)
        x = np.log1p((two_hc2 / (wl_cm ** 5)) / b_equiv)
    return C2_CM_K / np.maximum(wl_cm * x, 1.0e-30)


def _page_structure(model: AtmosphereModel) -> plt.Figure:
    x = model.log_tau_ross
    p_nuc_arr = np.array([st.P_nuc for st in model.eos_states], dtype=np.float64)

    fig, axes = plt.subplots(2, 4, figsize=(16.0, 8.5), sharex=True)
    ax = axes.ravel()

    ax[0].plot(x, model.T, color="C3", lw=1.8)
    ax[0].set_title("Temperature T")
    ax[0].set_ylabel("T [K]")

    ax[1].plot(x, _safe_log10(model.P_gas, 1e-30), color="C0", lw=1.8, label="log10 P_gas")
    ax[1].plot(x, _safe_log10(p_nuc_arr, 1e-30), color="C4", lw=1.3, ls="-.", label="log10 P_nuc")
    ax[1].plot(x, _safe_log10(model.P_e, 1e-30), color="C1", lw=1.4, ls="--", label="log10 P_e")
    ax[1].plot(x, _safe_log10(model.P_rad, 1e-30), color="C2", lw=1.4, ls=":", label="log10 P_rad")
    ax[1].set_title("Pressures (Gas, Nuclei, Electron, Rad)")
    ax[1].set_ylabel("log10 P [dyn/cm^2]")
    ax[1].legend(fontsize=7.5, loc="best")

    ax[2].plot(x, _safe_log10(model.rho, 1e-30), color="C4", lw=1.8)
    ax[2].set_title("Mass Density")
    ax[2].set_ylabel("log10 rho [g/cm^3]")

    ax[3].plot(x, _safe_log10(model.chi_ross, 1e-30), color="C5", lw=1.8)
    ax[3].set_title("Rosseland Opacity")
    ax[3].set_ylabel("log10 chi_Ross [cm^2/g]")

    ax[4].plot(x, _safe_log10(model.rhox, 1e-30), color="C6", lw=1.8)
    ax[4].set_title("Column Mass RHOX")
    ax[4].set_ylabel("log10 RHOX [g/cm^2]")

    if _is_pp(model):
        z_km = (model.r - model.R1) / 1.0e5
        ax[5].plot(x, z_km, color="C7", lw=1.8)
        ax[5].axhline(0.0, color="0.4", lw=0.8, ls="--")
        ax[5].set_title("Height z above tau_Ross = 1 (plane-parallel)")
        ax[5].set_ylabel("z [km]")

        g_eff = np.maximum(10.0 ** float(model.logg) - model.g_rad, 0.0)
        ax[6].plot(x, _safe_log10(g_eff, 1e-30), color="C8", lw=1.8, label="g - g_rad")
        ax[6].axhline(float(model.logg), color="0.4", lw=0.8, ls="--", label="log g")
        ax[6].set_title("Effective Gravity (constant g, plane-parallel)")
        ax[6].set_ylabel("log10 g_eff [cm/s^2]")
        ax[6].legend(fontsize=8, loc="best")
    else:
        ext_pct = (model.r - model.R1) / max(model.R1, 1.0) * 100.0
        ax[5].plot(x, ext_pct, color="C7", lw=1.8)
        ax[5].axhline(0.0, color="0.4", lw=0.8, ls="--")
        ax[5].set_title("Spherical Extension (r - R1)/R1")
        ax[5].set_ylabel("Extension [%]")

        ax[6].plot(x, model.r / R_SUN, color="C8", lw=1.8)
        ax[6].axhline(model.R1 / R_SUN, color="0.4", lw=0.8, ls="--", label="R1 (tau=1)")
        ax[6].set_title("Radius r(tau_Ross)")
        ax[6].set_ylabel("r [Rsun]")
        ax[6].legend(fontsize=8, loc="best")

    ax[7].plot(x, _safe_log10_masked(model.n_e, 0.0), color="C9", lw=1.8)
    ax[7].set_title("Electron Number Density")
    ax[7].set_ylabel("log10 n_e [cm^-3]")

    for a in ax:
        a.axvline(0.0, color="0.6", lw=0.7, ls=":")
        a.grid(True, alpha=0.3, lw=0.6)
    for a in axes[1, :]:
        a.set_xlabel("log10(tau_Ross)")

    fig.suptitle(
        _model_header(model, f"Page 1/{TOTAL_PAGES} — Atmospheric Structure & {'Plane-Parallel' if _is_pp(model) else 'Spherical'} Geometry"),
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def _page_energy_transport(model: AtmosphereModel) -> plt.Figure:
    x = model.log_tau_ross
    x_mid = 0.5 * (x[:-1] + x[1:])
    pp = _is_pp(model)
    nd = len(model.T)
    # Geometric radii: shell radii (spherical) or constant R1 (plane-parallel: no area factors)
    r_geo = np.full(nd, model.R1) if pp else model.r
    r_mid = 0.5 * (r_geo[:-1] + r_geo[1:])
    flux_bol = SIGMA_SB * (model.teff ** 4)
    lum_rad = ((r_mid / model.R1) ** 2) * model.F_rad_mid / max(flux_bol, 1e-30)
    lum_conv = ((r_mid / model.R1) ** 2) * model.F_conv_mid / max(flux_bol, 1e-30)
    lum_tot = lum_rad + lum_conv

    mass_g = model.mass_msun * M_SUN
    g_grav = (
        np.full(nd, 10.0 ** float(model.logg)) if pp else G_GRAV * mass_g / np.maximum(model.r * model.r, 1.0)
    )
    grad_rad = np.diff(np.log(np.maximum(model.T, 100.0))) / np.maximum(
        np.diff(np.log(np.maximum(model.P_gas, 1e-30))), 1e-8
    )
    nad_mid = 0.5 * (
        np.array([st.nabla_ad for st in model.eos_states[:-1]], dtype=np.float64)
        + np.array([st.nabla_ad for st in model.eos_states[1:]], dtype=np.float64)
    )

    k_switch = max(10, min(int(np.searchsorted(model.tau_ross, 0.025)), nd - 10))
    dr_mid = np.maximum(model.r[:-1] - model.r[1:], 1.0)
    dr_cell = np.empty(nd, dtype=np.float64)
    dr_cell[0] = 0.5 * dr_mid[0]
    dr_cell[1:-1] = 0.5 * (dr_mid[:-1] + dr_mid[1:])
    dr_cell[-1] = 0.5 * dr_mid[-1]

    has_exact_q = (
        model.q_rad is not None
        and model.q_thermal is not None
        and len(model.q_rad) == nd
        and len(model.q_thermal) == nd
    )
    div_res_pct = np.full(k_switch + 1, np.nan, dtype=np.float64)
    if has_exact_q:
        for k in range(k_switch + 1):
            fc_out = (r_mid[k - 1] ** 2) * model.F_conv_mid[k - 1] if k > 0 else 0.0
            fc_in = (r_mid[k] ** 2) * model.F_conv_mid[k] if k < nd - 1 else 0.0
            div_f_conv = (fc_out - fc_in) / max(r_geo[k] * r_geo[k] * dr_cell[k], 1.0)
            q_norm = max(float(model.q_thermal[k]), 1.0e-30)
            div_res_pct[k] = (
                (float(model.q_thermal[k]) - float(model.q_rad[k]) + div_f_conv) / q_norm
            ) * 100.0

    flux_res_pct = (lum_tot[k_switch:] - 1.0) * 100.0

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), sharex=True)
    ax = axes.ravel()

    ax[0].plot(x_mid, lum_rad, color="C0", lw=1.8, label="Radiative L_rad/L")
    ax[0].plot(x_mid, lum_conv, color="C1", lw=1.8, label="Convective L_conv/L")
    ax[0].plot(x_mid, lum_tot, color="k", lw=1.5, ls="--", label="Total (L_rad+L_conv)/L")
    ax[0].axhline(1.0, color="0.5", lw=0.8, ls=":")
    ax[0].set_title("Normalized Flux (plane-parallel)" if pp else "Normalized Spherical Luminosity")
    ax[0].set_ylabel("L(r) / L_target")
    ax[0].set_ylim(-0.15, max(1.35, float(np.nanmax(lum_tot)) * 1.1))
    ax[0].legend(fontsize=8, loc="best")

    if has_exact_q:
        ax[1].plot(
            x[: k_switch + 1], div_res_pct, color="C4", lw=1.7, marker=".", ms=3.0, label="Div residual (tau<=0.025)",
        )
    ax[1].plot(
        x_mid[k_switch:], flux_res_pct, color="C2", lw=1.7, marker=".", ms=3.0, label="Flux residual (tau>0.025)",
    )
    ax[1].axvline(x[k_switch], color="0.45", lw=0.9, ls="--", label="k_switch")
    ax[1].axhline(0.0, color="0.4", lw=0.8, ls=":")
    ax[1].set_title("Split Residual: Divergence vs. Flux")
    ax[1].set_ylabel("Residual [%]")
    ax[1].legend(fontsize=7.5, loc="best")

    ax[2].plot(x, model.v_conv_layer / 1e5, color="C1", lw=1.8, label="v_conv [km/s]")
    ax[2].plot(x, model.v_sound / 1e5, color="C0", lw=1.5, ls="--", label="v_sound [km/s]")
    ax[2].plot(x, np.full_like(x, model.vmicro_kms), color="C3", lw=1.2, ls=":", label="vmicro [km/s]")
    ax[2].set_title("Velocities (Convective, Sound, Microturb)")
    ax[2].set_ylabel("Velocity [km/s]")
    ax[2].legend(fontsize=8, loc="best")

    ax[3].plot(x, np.where(model.g_rad > 0.0, model.g_rad, np.nan), color="C4", lw=1.8, label="g_rad")
    ax[3].plot(x, g_grav, color="0.3", lw=1.3, ls="--", label=("g = 10^logg (plane-parallel)" if pp else "g_grav = GM/r^2"))
    ax[3].set_yscale("log")
    ax[3].set_title("Radiative vs. Gravitational Acceleration")
    ax[3].set_ylabel("Acceleration [cm/s^2]")
    ax[3].legend(fontsize=8, loc="best")

    ax[4].plot(x_mid, grad_rad, color="C0", lw=1.6, label="nabla_actual (dlnT/dlnP)")
    ax[4].plot(x_mid, nad_mid, color="C3", lw=1.6, ls="--", label="nabla_ad")
    ax[4].set_title(f"Temperature Gradients (alpha_MLT={model.alpha_mlt:.2f})")
    ax[4].set_ylabel("d ln T / d ln P")
    ax[4].legend(fontsize=8, loc="best")

    ax[5].plot(x_mid, _safe_log10_masked(np.abs(model.F_conv_mid), 1e-30), color="C1", lw=1.8, label="log10 |F_conv|")
    ax[5].plot(x_mid, _safe_log10(np.abs(model.F_rad_mid), 1e-30), color="C0", lw=1.5, ls="--", label="log10 |F_rad|")
    ax[5].set_title("Convective vs. Radiative Flux")
    ax[5].set_ylabel("log10 |F| [erg/cm^2/s]")
    ax[5].legend(fontsize=8, loc="best")

    for a in ax:
        a.axvline(0.0, color="0.6", lw=0.7, ls=":")
        a.grid(True, alpha=0.3, lw=0.6)
    for a in axes[1, :]:
        a.set_xlabel("log10(tau_Ross)")

    fig.suptitle(
        _model_header(model, f"Page 2/{TOTAL_PAGES} — Energy Transport, Split Residuals & Accelerations"),
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def _page_thermodynamics(model: AtmosphereModel) -> plt.Figure:
    x = model.log_tau_ross
    sts = model.eos_states
    cp_arr = np.array([st.c_p for st in sts], dtype=np.float64)
    q_arr = np.array([st.Q_thermo for st in sts], dtype=np.float64)
    nad_arr = np.array([st.nabla_ad for st in sts], dtype=np.float64)
    g1_arr = np.array([st.gamma_1 for st in sts], dtype=np.float64)
    mu_arr = np.array([st.mu for st in sts], dtype=np.float64)
    nhm_arr = np.array([st.n_h_minus for st in sts], dtype=np.float64)
    h_spec_arr = np.array([st.h_spec for st in sts], dtype=np.float64)
    u_spec_arr = np.array([st.u_spec for st in sts], dtype=np.float64)
    p6_arr = np.array([st.P_6 for st in sts], dtype=np.float64)

    fig, axes = plt.subplots(2, 4, figsize=(16.0, 8.5), sharex=True)
    ax = axes.ravel()

    ax[0].plot(x, _safe_log10(cp_arr, 1e-30), color="C0", lw=1.8)
    ax[0].set_title("Isobaric Specific Heat c_p")
    ax[0].set_ylabel("log10 c_p [erg/g/K]")

    ax[1].plot(x, q_arr, color="C1", lw=1.8)
    ax[1].set_title("Thermal Expansion Factor Q")
    ax[1].set_ylabel("Q = -(d ln rho / d ln T)_P")

    ax[2].plot(x, nad_arr, color="C2", lw=1.8)
    ax[2].set_title("Adiabatic Gradient nabla_ad")
    ax[2].set_ylabel("nabla_ad")

    ax[3].plot(x, g1_arr, color="C3", lw=1.8)
    ax[3].set_title("First Adiabatic Exponent Gamma_1")
    ax[3].set_ylabel("Gamma_1")

    ax[4].plot(x, mu_arr, color="C4", lw=1.8)
    ax[4].set_title("Mean Molecular Weight mu")
    ax[4].set_ylabel("mu [amu]")

    ax[5].plot(x, _safe_log10_masked(model.n_e, 0.0), color="C5", lw=1.8, label="log10 n_e")
    ax[5].plot(x, _safe_log10_masked(nhm_arr, 0.0), color="C6", lw=1.6, ls="--", label="log10 n(H-)")
    ax[5].set_title("Electron & H- Number Densities")
    ax[5].set_ylabel("log10 n [cm^-3]")
    ax[5].legend(fontsize=8, loc="best")

    ax[6].plot(x, h_spec_arr, color="C7", lw=1.8, label="Specific enthalpy h")
    ax[6].plot(x, u_spec_arr, color="C8", lw=1.5, ls="--", label="Specific internal energy u")
    ax[6].set_title("Enthalpy & Internal Energy")
    ax[6].set_ylabel("[erg/g]")
    ax[6].legend(fontsize=8, loc="best")

    ax[7].plot(x, _safe_log10(p6_arr, 1e-30), color="C9", lw=1.8, label="log10 P_6 (vdW)")
    ax[7].plot(x, _safe_log10(model.P_gas, 1e-30), color="0.35", lw=1.3, ls="--", label="log10 P_gas")
    ax[7].set_title("vdW Perturber Pressure P_6")
    ax[7].set_ylabel("log10 P [dyn/cm^2]")
    ax[7].legend(fontsize=8, loc="best")

    for a in ax:
        a.axvline(0.0, color="0.6", lw=0.7, ls=":")
        a.grid(True, alpha=0.3, lw=0.6)
    for a in axes[1, :]:
        a.set_xlabel("log10(tau_Ross)")

    fig.suptitle(
        _model_header(model, f"Page 3/{TOTAL_PAGES} — EOS Thermodynamics, Enthalpy & Perturbers"),
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def _page_chemistry(model: AtmosphereModel) -> plt.Figure:
    x = model.log_tau_ross
    sts = model.eos_states

    watch_mols = ["H2", "CO", "H2O", "OH", "TiO", "VO", "ZrO", "CN", "CH", "NH", "SiO", "HCN", "C2H2", "C3"]
    mol_logp = {
        m: np.array([math.log10(max(st.n_mol.get(m, 0.0) * K_BOLTZ * st.T, 1e-30)) for st in sts], dtype=np.float64)
        for m in watch_mols
    }

    hi_frac = np.array([st.n_atom[1, 0] / max(np.sum(st.n_atom[1, :]), 1e-30) for st in sts], dtype=np.float64)
    hii_frac = np.array([st.n_atom[1, 1] / max(np.sum(st.n_atom[1, :]), 1e-30) for st in sts], dtype=np.float64)
    fei_frac = np.array([st.n_atom[26, 0] / max(np.sum(st.n_atom[26, :]), 1e-30) for st in sts], dtype=np.float64)
    feii_frac = np.array([st.n_atom[26, 1] / max(np.sum(st.n_atom[26, :]), 1e-30) for st in sts], dtype=np.float64)
    feiii_frac = np.array([st.n_atom[26, 2] / max(np.sum(st.n_atom[26, :]), 1e-30) for st in sts], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.8), sharex=True)

    plot_idx = 0
    for m in watch_mols:
        if float(np.max(mol_logp[m])) > -25.0:
            color, ls = _cycle_color_and_style(plot_idx)
            axes[0].plot(x, mol_logp[m], lw=1.5, color=color, ls=ls, label=m)
            plot_idx += 1
    axes[0].set_title("Core Molecular Partial Pressures")
    axes[0].set_xlabel("log10(tau_Ross)")
    axes[0].set_ylabel("log10 P_mol [dyn/cm^2]")
    axes[0].set_ylim(-25.0, max(2.0, float(np.max(_safe_log10(model.P_gas, 1e-30))) + 0.5))
    axes[0].axvline(0.0, color="0.6", lw=0.7, ls=":")
    axes[0].grid(True, alpha=0.3, lw=0.6)
    axes[0].legend(fontsize=8, ncol=2, loc="best", handlelength=2.4)

    axes[1].plot(x, hi_frac, lw=1.8, label="H I / H_tot")
    axes[1].plot(x, hii_frac, lw=1.8, ls="--", label="H II / H_tot")
    axes[1].plot(x, fei_frac, lw=1.6, label="Fe I / Fe_tot")
    axes[1].plot(x, feii_frac, lw=1.6, ls="--", label="Fe II / Fe_tot")
    axes[1].plot(x, feiii_frac, lw=1.4, ls=":", label="Fe III / Fe_tot")
    axes[1].set_title("Hydrogen & Iron Ionization Fractions")
    axes[1].set_xlabel("log10(tau_Ross)")
    axes[1].set_ylabel("Ionization Fraction")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].axvline(0.0, color="0.6", lw=0.7, ls=":")
    axes[1].grid(True, alpha=0.3, lw=0.6)
    axes[1].legend(fontsize=8, loc="best")

    fig.suptitle(
        _model_header(model, f"Page 4/{TOTAL_PAGES} — Primary Molecular Equilibria & Ionization"),
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def _page_extended_chem_and_donors(model: AtmosphereModel) -> plt.Figure:
    """Extended polyatomic/oxide partial pressures + electron donor (Na, K, Ca, Mg, Al) ionization."""
    x = model.log_tau_ross
    sts = model.eos_states

    extra_mols = [
        "TiO2", "ZrO2", "SiO2", "VO2", "CaOH", "NaOH", "KOH",
        "CH4", "NH3", "CO2", "H2S", "SiC2", "C2H", "C3H",
    ]
    extra_logp = {
        m: np.array([math.log10(max(st.n_mol.get(m, 0.0) * K_BOLTZ * st.T, 1e-30)) for st in sts], dtype=np.float64)
        for m in extra_mols
    }

    donors = [("Na", 11), ("K", 19), ("Ca", 20), ("Mg", 12), ("Al", 13)]
    donor_ion_frac = {}
    for sym, z in donors:
        donor_ion_frac[sym] = np.array(
            [st.n_atom[z, 1] / max(float(np.sum(st.n_atom[z, :])), 1e-30) for st in sts],
            dtype=np.float64,
        )

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.8), sharex=True)

    plot_idx = 0
    for m in extra_mols:
        if float(np.max(extra_logp[m])) > -28.0:
            color, ls = _cycle_color_and_style(plot_idx)
            axes[0].plot(x, extra_logp[m], lw=1.5, color=color, ls=ls, label=m)
            plot_idx += 1
    plotted_any = plot_idx > 0
    if not plotted_any:
        axes[0].text(
            0.5,
            0.5,
            "All tracked trace polyatomics < 1e-28 dyn/cm^2",
            transform=axes[0].transAxes,
            ha="center",
            va="center",
        )
    axes[0].set_title("Trace Polyatomics & Metal Oxides/Hydroxides")
    axes[0].set_xlabel("log10(tau_Ross)")
    axes[0].set_ylabel("log10 P_mol [dyn/cm^2]")
    axes[0].set_ylim(-28.0, max(0.0, float(np.max(_safe_log10(model.P_gas, 1e-30))) + 0.5))
    axes[0].axvline(0.0, color="0.6", lw=0.7, ls=":")
    axes[0].grid(True, alpha=0.3, lw=0.6)
    if plotted_any:
        axes[0].legend(fontsize=8, ncol=4, loc="best", handlelength=2.4)

    for sym, _ in donors:
        axes[1].plot(x, donor_ion_frac[sym], lw=1.7, label=f"{sym} II / {sym}_tot")
    axes[1].set_title("Electron Donor Singly-Ionized Fractions")
    axes[1].set_xlabel("log10(tau_Ross)")
    axes[1].set_ylabel("Ionized Fraction n(X II) / n(X_tot)")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].axvline(0.0, color="0.6", lw=0.7, ls=":")
    axes[1].grid(True, alpha=0.3, lw=0.6)
    axes[1].legend(fontsize=8, loc="best")

    fig.suptitle(
        _model_header(model, f"Page 5/{TOTAL_PAGES} — Extended Chemistry & Electron Donor Ionization"),
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def _page_remaining_species_and_atoms(model: AtmosphereModel) -> plt.Figure:
    """Remaining 30 molecules in EOSState.n_mol + He, C, O, Ti ionization fractions."""
    x = model.log_tau_ross
    sts = model.eos_states

    already_plotted = {
        "H2", "CO", "H2O", "OH", "TiO", "VO", "ZrO", "CN", "CH", "NH", "SiO", "HCN", "C2H2", "C3",
        "TiO2", "ZrO2", "SiO2", "VO2", "CaOH", "NaOH", "KOH", "CH4", "NH3", "CO2", "H2S", "SiC2", "C2H", "C3H",
    }
    rem_mols = [spec.name for spec in MOLECULE_SPECS if spec.name not in already_plotted]
    rem_logp = {
        m: np.array([math.log10(max(st.n_mol.get(m, 0.0) * K_BOLTZ * st.T, 1e-30)) for st in sts], dtype=np.float64)
        for m in rem_mols
    }

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.8), sharex=True)

    plot_idx = 0
    for m in rem_mols:
        if float(np.max(rem_logp[m])) > -28.0:
            color, ls = _cycle_color_and_style(plot_idx)
            axes[0].plot(x, rem_logp[m], lw=1.35, color=color, ls=ls, label=m)
            plot_idx += 1
    plotted_any = plot_idx > 0
    if not plotted_any:
        axes[0].text(
            0.5,
            0.5,
            "All remaining minor molecules < 1e-28 dyn/cm^2",
            transform=axes[0].transAxes,
            ha="center",
            va="center",
        )
    axes[0].set_title(f"Remaining Network Molecules ({len(rem_mols)} species)")
    axes[0].set_xlabel("log10(tau_Ross)")
    axes[0].set_ylabel("log10 P_mol [dyn/cm^2]")
    axes[0].set_ylim(-28.0, max(0.0, float(np.max(_safe_log10(model.P_gas, 1e-30))) + 0.5))
    axes[0].axvline(0.0, color="0.6", lw=0.7, ls=":")
    axes[0].grid(True, alpha=0.3, lw=0.6)
    if plotted_any:
        axes[0].legend(fontsize=7.5, ncol=6, loc="best", handlelength=2.4)

    key_atoms = [("He", 2, 1), ("He", 2, 2), ("C", 6, 1), ("O", 8, 1), ("Ti", 22, 1), ("Ti", 22, 2)]
    for sym, z, stage in key_atoms:
        roman = ("I", "II", "III")[stage]
        frac = np.array(
            [st.n_atom[z, stage] / max(float(np.sum(st.n_atom[z, :])), 1e-30) for st in sts],
            dtype=np.float64,
        )
        axes[1].plot(x, frac, lw=1.6, label=f"{sym} {roman} / {sym}_tot")
    axes[1].set_title("He, C, O & Ti Ionization Stages")
    axes[1].set_xlabel("log10(tau_Ross)")
    axes[1].set_ylabel("Ionization Fraction")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].axvline(0.0, color="0.6", lw=0.7, ls=":")
    axes[1].grid(True, alpha=0.3, lw=0.6)
    axes[1].legend(fontsize=8, loc="best")

    fig.suptitle(
        _model_header(model, f"Page 6/{TOTAL_PAGES} — Remaining Molecular Species & Key Ionization Stages"),
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def _page_abundances(model: AtmosphereModel) -> plt.Figure:
    """Plot elemental log10(eps_Z) pattern and ATLAS9 abundance change offsets."""
    ab = model.abund
    zs = np.arange(1, 93, dtype=int)
    eps = ab.log_eps[1:93]
    valid = eps > -90.0

    # Solar baseline (the model's solar abundance table, GAS07 by default) for differential [Z/H] offsets
    solar_eps = np.asarray(getattr(ab, "solar_log_eps", SOLAR_LOG_EPS))[1:93]
    delta_met = np.where((zs >= 3) & valid & (solar_eps > -90.0), eps - solar_eps, 0.0)

    # Key elements, highlighted identically (same Z, same colour) in both panels
    key_symbols = {6: "C", 8: "O", 12: "Mg", 14: "Si", 20: "Ca", 22: "Ti", 26: "Fe"}
    key_z = np.array(sorted(key_symbols), dtype=int)
    key_label = "Key elements (" + ", ".join(key_symbols[int(z)] for z in key_z) + ")"
    is_key = np.isin(zs, key_z)

    fig, axes = plt.subplots(2, 1, figsize=(14.5, 8.2), sharex=True)

    axes[0].plot(zs[valid], eps[valid], color="C0", lw=1.4, marker="o", ms=3.5, label="log10(N_Z / N_H) + 12")
    axes[0].scatter(
        key_z,
        eps[key_z - 1],
        color="C3",
        zorder=4,
        s=28,
        label=key_label,
    )
    axes[0].set_title(f"Elemental Abundance Pattern (Z = 1..92, atlas_scale={ab.atlas_scale:.4g})")
    axes[0].set_ylabel("log10(eps_Z)")
    axes[0].grid(True, alpha=0.3, lw=0.6)
    axes[0].legend(fontsize=8.5, loc="best")

    metals_valid = valid & (zs >= 3)
    other_metals = metals_valid & ~is_key
    key_metals = metals_valid & is_key
    axes[1].bar(
        zs[other_metals],
        delta_met[other_metals],
        color="C2",
        width=0.75,
        alpha=0.85,
        label=f"eps_Z - eps_Z,solar ([Z/H], solar = {getattr(ab, 'solar_label', 'GAS07')})",
    )
    axes[1].bar(
        zs[key_metals],
        delta_met[key_metals],
        color="C3",
        width=0.75,
        alpha=0.9,
        label=f"{key_label}: [Z/H]",
    )
    axes[1].axhline(0.0, color="0.35", lw=0.9, ls="--")
    axes[1].set_title("Differential Abundance Offsets from Solar")
    axes[1].set_xlabel("Atomic Number Z")
    axes[1].set_ylabel("Delta [dex]")
    axes[1].grid(True, alpha=0.3, lw=0.6)
    axes[1].legend(fontsize=8.5, loc="best")

    fig.suptitle(
        _model_header(model, f"Page 7/{TOTAL_PAGES} — Elemental Composition & Abundance Scaling"),
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def _page_spectrum_and_summary(model: AtmosphereModel) -> plt.Figure:
    wl = np.asarray(model.wl_nm, dtype=np.float64)
    h_surf = np.maximum(np.asarray(model.H_surf_lam, dtype=np.float64), 1e-30)

    fig = plt.figure(figsize=(15.0, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0])

    ax_spec = fig.add_subplot(gs[0, :])
    ax_spec.loglog(wl, h_surf, color="C0", lw=1.0)
    ax_spec.set_title("Emergent Surface Eddington Flux H_lambda(tau=0)")
    ax_spec.set_xlabel("Wavelength [nm]")
    ax_spec.set_ylabel("H_lambda [erg/cm^2/s/cm/sr]")
    ax_spec.grid(True, which="both", alpha=0.25, lw=0.5)

    ax_zoom = fig.add_subplot(gs[1, 0])
    m_opt = (wl >= 350.0) & (wl <= 2500.0)
    if np.any(m_opt):
        ax_zoom.plot(wl[m_opt], h_surf[m_opt], color="C2", lw=0.9, rasterized=True)
    ax_zoom.set_title("Optical–NIR Detail (350–2500 nm)")
    ax_zoom.set_xlabel("Wavelength [nm]")
    ax_zoom.set_ylabel("H_lambda")
    ax_zoom.grid(True, alpha=0.3, lw=0.6)

    ax_info = fig.add_subplot(gs[1, 1])
    ax_info.axis("off")
    ab = model.abund
    t_tau1 = float(np.interp(0.0, model.log_tau_ross, model.T))
    log_pg_tau1 = float(np.interp(0.0, model.log_tau_ross, np.log10(np.maximum(model.P_gas, 1e-30))))
    summary_lines = [
        "MODEL SUMMARY",
        "-" * 44,
        f"Teff = {model.teff:.1f} K | logg = {model.logg:+.2f} | "
        + ("Geometry = plane-parallel" if _is_pp(model) else f"Mass = {model.mass_msun:.2f} Msun"),
        (
            f"Atmosphere height z0 = {(model.r[0] - model.R1) / 1.0e5:.1f} km above tau_Ross = 1"
            if _is_pp(model)
            else f"R1(tau=1) = {model.R1:.4e} cm ({model.R1 / R_SUN:.2f} Rsun)"
        ),
        f"Abundances: [M/H]={ab.m_h:+.2f}, [a/M]={ab.alpha_m:+.2f}, [C/M]={ab.c_m:+.2f}, [O/M]={ab.o_m:+.2f}",
        f"Mass fracs: X={ab.x_mass:.4f}, Y={ab.y_mass:.4f}, Z={ab.z_mass:.5f} | C/O={ab.c_to_o:.3f}",
        f"T_top = {model.T[0]:.1f} K | T(tau=1) = {t_tau1:.1f} K | T_bot = {model.T[-1]:.1f} K",
        f"log10 Pg(tau=1) = {log_pg_tau1:.3f} | PRADK = {model.pradk:.3e}",
        f"z0/R1 = {(model.r[0] - model.R1) / max(model.R1, 1.0):.3f} | alpha_MLT = {model.alpha_mlt:.2f}"
        + (
            ""
            if model.alpha_mlt_source == "fixed"
            else f" [{model.alpha_mlt_source.split(',')[0]}{', clamped' if 'clamped' in model.alpha_mlt_source else ''}]"
        ),
        f"Convergence: {'CONVERGED' if model.converged else 'NOT CONVERGED'} ({model.n_iterations} iters)",
        f"Max flux err = {model.max_flux_err_pct:.2f}% | Max div err = {model.max_div_err_pct:.2f}%",
        f"Layers: {len(model.T)} | Wavelength pts: {len(wl):,} ({wl[0]:.1f}–{wl[-1]:.1f} nm) | Molecules: {len(model.molecules)}",
    ]
    ax_info.text(
        0.02,
        0.95,
        "\n".join(summary_lines),
        transform=ax_info.transAxes,
        va="top",
        ha="left",
        fontsize=9.2,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", fc="#f8f9fa", ec="#cccccc"),
    )

    fig.suptitle(
        _model_header(model, f"Page 8/{TOTAL_PAGES} — Emergent Flux Spectrum & Summary"),
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def _page_brightness_temperature(model: AtmosphereModel) -> plt.Figure:
    """Plot emergent brightness temperature T_b(lambda) across full and optical-NIR bands."""
    wl = np.asarray(model.wl_nm, dtype=np.float64)
    r_ratio = 1.0 if _is_pp(model) else float(model.r[0] / model.R1) if (model.r is not None and len(model.r) > 0 and model.R1 > 0.0) else 1.0
    tb = _brightness_temp_k(wl, model.H_surf_lam, r_surf_over_r1=r_ratio)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.8))

    axes[0].semilogx(wl, tb, color="C3", lw=1.0, rasterized=True, label="T_b(lambda)")
    axes[0].axhline(model.teff, color="0.35", lw=1.0, ls="--", label=f"Teff = {model.teff:.0f} K")
    axes[0].set_title("Brightness Temperature T_b(lambda) — Full Grid")
    axes[0].set_xlabel("Wavelength [nm]")
    axes[0].set_ylabel("Brightness Temperature T_b [K]")
    axes[0].grid(True, which="both", alpha=0.25, lw=0.5)
    axes[0].legend(fontsize=8.5, loc="best")

    m_zoom = (wl >= 400.0) & (wl <= 2500.0)
    if np.any(m_zoom):
        axes[1].plot(wl[m_zoom], tb[m_zoom], color="C0", lw=0.9, rasterized=True, label="T_b(lambda)")
    axes[1].axhline(model.teff, color="0.35", lw=1.0, ls="--", label=f"Teff = {model.teff:.0f} K")
    axes[1].set_title("Brightness Temperature T_b(lambda) — Optical to MIR (0.4–2.5 um)")
    axes[1].set_xlabel("Wavelength [nm]")
    axes[1].set_ylabel("Brightness Temperature T_b [K]")
    axes[1].grid(True, alpha=0.3, lw=0.6)
    axes[1].legend(fontsize=8.5, loc="best")

    fig.suptitle(
        _model_header(model, f"Page 9/{TOTAL_PAGES} — Emergent Brightness Temperature Spectrum"),
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def _parse_convergence_log(log_path: Optional[str]) -> Dict[str, np.ndarray]:
    """Parse per-iteration max|div|, max|flux|, T_top, T(tau=1), z0/R1, and rejections from .log."""
    if not log_path or not os.path.exists(log_path):
        return {}

    iters: List[int] = []
    stage_nums: List[int] = []
    stage_labels: List[str] = []
    div_pct: List[float] = []
    flux_pct: List[float] = []
    t_top: List[float] = []
    t_tau1: List[float] = []
    z0_r1: List[float] = []
    reject_iters: List[int] = []

    cur_stage = 0
    cur_stage_name = "Stage"

    with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m_st = _STAGE_RE.search(line)
            if m_st:
                cur_stage += 1
                cur_stage_name = m_st.group(1).strip()
                continue

            if _REJECT_RE.search(line) and iters:
                reject_iters.append(iters[-1])
                continue

            m_it = _ITER_RE.match(line.rstrip("\r\n"))
            if m_it:
                iters.append(len(iters) + 1)
                stage_nums.append(cur_stage if cur_stage > 0 else 1)
                stage_labels.append(cur_stage_name)
                div_pct.append(float(m_it.group("div")))
                flux_pct.append(float(m_it.group("flux")))
                t_top.append(float(m_it.group("t_top")))
                t_tau1.append(float(m_it.group("t_tau1")))
                z_str = m_it.group("z0_r1")
                z0_r1.append(float(z_str) if z_str is not None else float("nan"))

    if not iters:
        return {}

    return {
        "iter": np.asarray(iters, dtype=np.int32),
        "stage": np.asarray(stage_nums, dtype=np.int32),
        "stage_labels": np.asarray(stage_labels, dtype=object),
        "div_pct": np.asarray(div_pct, dtype=np.float64),
        "flux_pct": np.asarray(flux_pct, dtype=np.float64),
        "t_top": np.asarray(t_top, dtype=np.float64),
        "t_tau1": np.asarray(t_tau1, dtype=np.float64),
        "z0_r1": np.asarray(z0_r1, dtype=np.float64),
        "reject_iters": np.asarray(reject_iters, dtype=np.int32),
    }


def _resolve_log_path(pdf_path: str, log_path: Optional[str] = None) -> Optional[str]:
    if log_path is not None and os.path.exists(log_path):
        return log_path
    stem_base = pdf_path[:-16] if pdf_path.endswith("_diagnostics.pdf") else os.path.splitext(pdf_path)[0]
    for candidate in (stem_base + ".log", os.path.splitext(pdf_path)[0] + ".log"):
        if os.path.exists(candidate):
            return candidate
    return log_path

def _page_starting_and_tau500(model: AtmosphereModel) -> plt.Figure:
    """Plot converged T(tau) vs. starting model and log10(tau_500nm) vs. log10(tau_Ross)."""
    x = model.log_tau_ross
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.8), sharex=True)

    axes[0].plot(x, model.T, color="C3", lw=1.8, label="Converged T")
    if model.T_init is not None and len(model.T_init) == len(x):
        axes[0].plot(x, model.T_init, color="C0", lw=1.5, ls="--", label="Starting T (gray+MLT)")
        axes[0].fill_between(
            x,
            np.minimum(model.T, model.T_init),
            np.maximum(model.T, model.T_init),
            color="0.85",
            alpha=0.5,
            label="|T - T_init|",
        )
    axes[0].set_title("Temperature Profile: Converged vs. Initial Guess")
    axes[0].set_xlabel("log10(tau_Ross)")
    axes[0].set_ylabel("Temperature [K]")
    axes[0].axvline(0.0, color="0.6", lw=0.7, ls=":")
    axes[0].grid(True, alpha=0.3, lw=0.6)
    axes[0].legend(fontsize=8.5, loc="best")

    if model.tau_500 is not None and len(model.tau_500) == len(x):
        lg_t5 = _safe_log10(model.tau_500, 1e-30)
        axes[1].plot(x, lg_t5, color="C2", lw=1.8, label="log10(tau_500nm)")
        axes[1].plot(x, x, color="0.45", lw=1.1, ls="--", label="1:1 (tau_500 = tau_Ross)")
    else:
        axes[1].text(
            0.5,
            0.5,
            "tau_500 not stored on model",
            transform=axes[1].transAxes,
            ha="center",
            va="center",
        )
    axes[1].set_title("500 nm Continuum Optical Depth vs. Rosseland Depth")
    axes[1].set_xlabel("log10(tau_Ross)")
    axes[1].set_ylabel("log10(tau_500nm)")
    axes[1].axvline(0.0, color="0.6", lw=0.7, ls=":")
    axes[1].grid(True, alpha=0.3, lw=0.6)
    axes[1].legend(fontsize=8.5, loc="best")

    fig.suptitle(
        _model_header(model, f"Page 10/{TOTAL_PAGES} — Line Blanketing Shift & 500 nm Depth Scale"),
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig

def _page_opacity_breakdown(model: AtmosphereModel) -> plt.Figure:
    """Plot continuum, atomic, molecular, and scattering opacities at key depths."""
    bd = model.opacity_breakdown
    if not bd:
        fig, ax = plt.subplots(figsize=(12.0, 6.0))
        ax.text(
            0.5,
            0.5,
            "opacity_breakdown not stored on model",
            transform=ax.transAxes,
            ha="center",
            va="center",
        )
        ax.axis("off")
        return fig

    wl = np.asarray(bd["wl_nm"], dtype=np.float64)
    lg_taus = np.asarray(bd["log_tau_ross"], dtype=np.float64)
    temps = np.asarray(bd["T"], dtype=np.float64)
    k_cont = np.asarray(bd["kappa_cont"], dtype=np.float64)
    k_atom = np.asarray(bd["kappa_atom"], dtype=np.float64)
    k_mol = np.asarray(bd["kappa_mol"], dtype=np.float64)
    s_scat = np.asarray(bd["sigma_scat"], dtype=np.float64)

    n_panels = len(lg_taus)
    ncols = 2
    nrows = max(1, (n_panels + 1) // 2)
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 4.4 * nrows), sharex=True, sharey=True)
    axes_arr = np.atleast_1d(axes).ravel()

    floor = 1.0e-30
    for idx in range(n_panels):
        ax = axes_arr[idx]
        ax.loglog(wl, np.maximum(k_atom[idx], floor), lw=1.0, rasterized=True, label="Atomic kappa_atom")
        ax.loglog(wl, np.maximum(k_mol[idx], floor), lw=1.0, rasterized=True, label="Molecular kappa_mol")
        ax.loglog(wl, np.maximum(k_cont[idx], floor), lw=2.0, c='k', rasterized=True, label="Continuum kappa_cont")
        ax.loglog(wl, np.maximum(s_scat[idx], floor), lw=2.0, c='r', ls="--", rasterized=True, label="Scattering sigma_scat")
        ax.set_title(f"log10(tau_Ross) = {lg_taus[idx]:+.2f}  (T = {temps[idx]:.0f} K)")
        ax.grid(True, which="both", alpha=0.25, lw=0.5)
        if idx == 0:
            ax.legend(fontsize=8, loc="best")

    for idx in range(n_panels, len(axes_arr)):
        axes_arr[idx].set_visible(False)

    for r_i in range(nrows):
        axes_arr[r_i * ncols].set_ylabel("Opacity [cm^-1]")
    for c_i in range(ncols):
        last_idx = (nrows - 1) * ncols + c_i
        if last_idx < len(axes_arr) and axes_arr[last_idx].get_visible():
            axes_arr[last_idx].set_xlabel("Wavelength [nm]")

    fig.suptitle(
        _model_header(model, f"Page 11/{TOTAL_PAGES} — Opacity Breakdown by Source"),
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig

def _page_top_molecular_opacities(model: AtmosphereModel) -> plt.Figure:
    """Rank the 10 strongest molecular opacity sources at the opacity-breakdown depths."""
    bd = model.opacity_breakdown
    if not bd or "mol_top_names" not in bd:
        fig, ax = plt.subplots(figsize=(12.0, 6.0))
        ax.text(
            0.5,
            0.5,
            "per-molecule opacity ranking not stored on model",
            transform=ax.transAxes,
            ha="center",
            va="center",
        )
        ax.axis("off")
        return fig

    names = np.asarray(bd["mol_top_names"], dtype=object)
    kmean = np.asarray(bd["mol_top_kmean"], dtype=np.float64)
    share = np.asarray(bd["mol_top_share_pct"], dtype=np.float64)
    dlog = np.asarray(bd["mol_top_dlog_ross"], dtype=np.float64)
    lg_taus = np.asarray(bd["log_tau_ross"], dtype=np.float64)
    temps = np.asarray(bd["T"], dtype=np.float64)
    chi_r = np.asarray(bd.get("chi_ross", np.full(len(lg_taus), np.nan)), dtype=np.float64)

    n_panels = len(lg_taus)
    ncols = 2
    nrows = max(1, (n_panels + 1) // 2)
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 4.6 * nrows))
    axes_arr = np.atleast_1d(axes).ravel()

    finite_k = kmean[np.isfinite(kmean) & (kmean > 0.0)]
    x_hi = float(finite_k.max()) * 300.0 if finite_k.size else 1.0
    x_lo = max(float(finite_k.min()) * 0.3, x_hi * 1.0e-12) if finite_k.size else 1.0e-12

    for idx in range(n_panels):
        ax = axes_arr[idx]
        valid = np.array([bool(n) and np.isfinite(k) and k > 0.0 for n, k in zip(names[idx], kmean[idx])])
        title = f"log10(tau_Ross) = {lg_taus[idx]:+.2f}  (T = {temps[idx]:.0f} K"
        if np.isfinite(chi_r[idx]):
            title += f", chi_Ross = {chi_r[idx]:.2e} cm^2/g"
        ax.set_title(title + ")", fontsize=10)
        if not np.any(valid):
            ax.text(0.5, 0.5, "no molecular opacity at this depth", transform=ax.transAxes, ha="center", va="center")
            ax.set_yticks([])
            continue
        n_v = int(np.sum(valid))
        y = np.arange(n_v)[::-1]
        ax.barh(y, kmean[idx][valid], color="C0", alpha=0.85)
        ax.set_yticks(y)
        ax.set_yticklabels([str(n) for n in names[idx][valid]])
        ax.set_xscale("log")
        ax.set_xlim(x_lo, x_hi)
        for yy, kv, sh, dl in zip(y, kmean[idx][valid], share[idx][valid], dlog[idx][valid]):
            dl_txt = f"{dl:+.3f}" if np.isfinite(dl) else "n/a"
            ax.text(kv * 1.15, yy, f"{sh:5.1f}% | dlog chi_R = {dl_txt}", va="center", fontsize=7.5)
        ax.grid(True, axis="x", which="both", alpha=0.25, lw=0.5)
        ax.set_xlabel("dB/dT-weighted mean opacity [cm^2/g]")

    for idx in range(n_panels, len(axes_arr)):
        axes_arr[idx].set_visible(False)

    fig.text(
        0.5,
        0.005,
        "Ranked by dB/dT (Rosseland)-weighted mean opacity per gram; % = share of total molecular opacity in that mean; "
        "dlog chi_R = change in log10(chi_Ross) if only that molecule is removed (small when bands overlap other sources).",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    fig.suptitle(
        _model_header(model, f"Page 12/{TOTAL_PAGES} — Top 10 Molecular Opacity Sources"),
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.025, 1.0, 1.0))
    return fig

def _page_convergence_history(model: AtmosphereModel, log_path: Optional[str]) -> plt.Figure:
    hist = _parse_convergence_log(log_path)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.5), sharex=True)
    ax = axes.ravel()

    if not hist:
        for a in ax:
            a.text(
                0.5,
                0.5,
                f"No iteration log entries found\n({log_path or 'no log path'})",
                transform=a.transAxes,
                ha="center",
                va="center",
                fontsize=10,
                color="0.4",
            )
            a.grid(True, alpha=0.3, lw=0.6)
    else:
        it = hist["iter"]
        stages = hist["stage"]
        stage_labels = hist["stage_labels"]
        rej_it = hist["reject_iters"]

        stage2_mask = stages >= 2
        stage2_start = int(it[stage2_mask][0]) if np.any(stage2_mask) else None
        stage1_name = str(stage_labels[0]) if len(stage_labels) > 0 else "Stage 1"
        stage2_name = str(stage_labels[stage2_mask][0]) if np.any(stage2_mask) else ""

        z0_vals = hist["z0_r1"] * 100.0
        d_t_tau1 = np.abs(np.diff(hist["t_tau1"], prepend=hist["t_tau1"][0]))

        series = [
            (ax[0], np.maximum(hist["div_pct"], 1e-4), "max|div| [%]", "Divergence Error History (max|div|)", "C0", True),
            (ax[1], np.maximum(hist["flux_pct"], 1e-4), "max|flux| [%]", "Flux Error History (max|flux|)", "C1", True),
            (ax[2], hist["t_top"], "T_top [K]", "Top Layer Temperature T_top", "C3", False),
            (ax[3], hist["t_tau1"], "T(tau=1) [K]", "Photospheric Temperature T(tau=1)", "C2", False),
            (ax[4], z0_vals, "z0 / R1 [%]", "Spherical Extension Evolution (z0/R1)", "C4", False),
            (ax[5], np.maximum(d_t_tau1, 1e-3), "|Delta T(tau=1)| [K]", "Step Change |Delta T(tau=1)|", "C5", True),
        ]

        for a, vals, ylabel, title, color, use_log in series:
            valid = np.isfinite(vals)
            if np.any(valid):
                a.plot(it[valid], vals[valid], color=color, lw=1.7, marker="o", ms=3.0)
            if len(rej_it) > 0:
                rej_mask = np.isin(it, rej_it) & valid
                if np.any(rej_mask):
                    a.scatter(
                        it[rej_mask],
                        vals[rej_mask],
                        color="red",
                        marker="x",
                        s=42,
                        zorder=5,
                        label="LM rejected step",
                    )
            if use_log:
                a.set_yscale("log")
            if stage2_start is not None:
                a.axvline(stage2_start - 0.5, color="0.35", lw=1.0, ls="--")
                y_top = a.get_ylim()[1]
                a.text(stage2_start - 0.8, y_top, stage1_name, ha="right", va="top", fontsize=8.0, color="0.3")
                a.text(stage2_start - 0.2, y_top, stage2_name, ha="left", va="top", fontsize=8.0, color="0.3")
            a.set_title(title)
            a.set_ylabel(ylabel)
            a.grid(True, which="both" if use_log else "major", alpha=0.3, lw=0.6)
            if len(rej_it) > 0 and a is ax[0]:
                a.legend(fontsize=8, loc="best")

    for a in axes[1, :]:
        a.set_xlabel("Iteration")

    fig.suptitle(
        _model_header(model, f"Page 13/{TOTAL_PAGES} — Solver Convergence & Extension History"),
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def save_detailed_model_pdf(
    model: AtmosphereModel,
    pdf_path: str,
    log_path: Optional[str] = None,
) -> str:
    """Render all diagnostic pages for ``model`` into a single multi-page PDF."""
    os.makedirs(os.path.dirname(os.path.abspath(pdf_path)), exist_ok=True)
    plt.rcParams["figure.max_open_warning"] = 0
    resolved_log = _resolve_log_path(pdf_path, log_path)
    tmp_pdf = pdf_path + ".tmp.pdf"
    with PdfPages(tmp_pdf) as pdf:
        for fig in (
            _page_structure(model),
            _page_energy_transport(model),
            _page_thermodynamics(model),
            _page_chemistry(model),
            _page_extended_chem_and_donors(model),
            _page_remaining_species_and_atoms(model),
            _page_abundances(model),
            _page_spectrum_and_summary(model),
            _page_brightness_temperature(model),
            _page_starting_and_tau500(model),
            _page_opacity_breakdown(model),
            _page_top_molecular_opacities(model),
            _page_convergence_history(model, resolved_log),
        ):
            try:
                pdf.savefig(fig, dpi=150)
            finally:
                plt.close(fig)
    os.replace(tmp_pdf, pdf_path)
    return pdf_path