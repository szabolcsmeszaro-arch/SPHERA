"""Standard MARCS (.mod) model atmosphere writer and structural validator."""

from datetime import datetime
import math
import re
from typing import Dict, List
import numpy as np
from scipy.interpolate import PchipInterpolator

from .constants import K_BOLTZ, PI, SIGMA_SB
from .continuum import compute_continuum_opacity
from .convection_hse import NU_MLT, Y_MLT
from .solar_abundances import DEFAULT_SOLAR_MIXTURE
from .eos_chemistry import EOSState, EOSSolver
from .solver import AtmosphereModel

L_SUN = 3.828e33  # Nominal IAU solar luminosity [erg / s]

# Standard 56-point MARCS log10(tau_Ross) depth grid:
# -5.0..-3.0 (step 0.2), -2.9..+1.0 (step 0.1), +1.2..+2.0 (step 0.2)
MARCS_LG_TAUR = np.concatenate([
    np.round(np.arange(-5.0, -3.0 + 1e-9, 0.2), 2),
    np.round(np.arange(-2.9, 1.0 + 1e-9, 0.1), 2),
    np.round(np.arange(1.2, 2.0 + 1e-9, 0.2), 2),
])
MARCS_LG_TAUR[40] = 0.0

_BLOCK1_SPECS = ("H I", "H-", "H2", "H2+", "H2O", "OH", "CH", "CO", "CN", "C2")
_BLOCK2_SPECS = ("N2", "O2", "NO", "NH", "TiO", "C2H2", "HCN", "C2H", "HS", "SiH", "C3H")
_BLOCK3_SPECS = ("C3", "CS", "SiC", "SiC2", "NS", "SiN", "SiO", "SO", "S2", "SiS")

_NUM_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][+-]?\d+)?")


def _parse_float_tokens(line: str) -> List[float]:
    """Extract floating-point tokens from a MARCS line, handling Fortran no-space negative columns."""
    return [float(tok.replace("D", "E").replace("d", "e")) for tok in _NUM_RE.findall(line)]


def _species_partial_pressure(st: EOSState, label: str) -> float:
    """Return partial pressure [dyn/cm^2] for a MARCS partial-pressure table species."""
    kT = K_BOLTZ * st.T
    if label == "H I":
        return float(st.n_atom[1, 0] * kT)
    if label == "H-":
        return float(st.n_h_minus * kT)
    mol_key = "SH" if label == "HS" else label
    return float(st.n_mol.get(mol_key, 0.0) * kT)


def _fmt_log_p(p_val: float) -> str:
    """Format log10 partial pressure in MARCS %7.2f with -30.00 floor."""
    if p_val <= 1.0e-30:
        lp = -30.0
    else:
        lp = max(math.log10(p_val), -30.0)
    return f"{lp:7.2f}"


def write_marcs_model(model: AtmosphereModel, output_path: str) -> str:
    """Write a converged AtmosphereModel to disk in standard MARCS (.mod) format."""
    ab = model.abund
    flux = SIGMA_SB * (model.teff ** 4)
    g_surf = 10.0 ** float(model.logg)
    pp = bool(getattr(model, "plane_parallel", False))
    # Plane-parallel models follow the MARCS convention: no mass, 1 cm radius, luminosity for that radius
    lum_lsun = 4.0 * PI * ((1.0 if pp else model.R1) ** 2) * flux / L_SUN
    yyyymmdd = datetime.now().strftime("%Y%m%d")

    model_id = (
        f"{'p' if pp else 's'}{model.teff:.0f}_g{model.logg:+.1f}_m{0.0 if pp else model.mass_msun:.1f}_"
        f"t{int(round(model.vmicro_kms)):02d}_x3_"
        f"z{ab.m_h:+.2f}_a{ab.alpha_m:+.2f}_c{ab.c_m:+.2f}_n+0.00_o{ab.o_m:+.2f}_r+0.00_s+0.00"
    )

    conv_str = "CONVERGED" if model.converged else "NOT CONVERGED"
    lines: List[str] = [
        model_id,
        (
            f"{model.teff:6.0f}.      Teff [K]   SPHERA 1D {'Plane-parallel' if pp else 'Spherical'} OS {conv_str} "
            f"(flux={model.max_flux_err_pct:.2f}%, div={model.max_div_err_pct:.2f}%); yyyymmdd={yyyymmdd}"
            + ("" if getattr(ab, "solar_mixture", DEFAULT_SOLAR_MIXTURE) == DEFAULT_SOLAR_MIXTURE
               else f"; solar abundances {ab.solar_label}")
        ),
        f"  {flux:10.4E} Flux [erg/cm2/s]",
        f"  {g_surf:10.4E} Surface gravity [cm/s2]",
        f"{model.vmicro_kms:5.1f}        Microturbulence parameter [km/s]",
        ("  0.0        No mass for plane-parallel models" if pp else f"{model.mass_msun:5.1f}        Mass [Msun]"),
        f"{ab.m_h:+6.2f}{ab.alpha_m:+6.2f} Metallicity [Fe/H] and [alpha/Fe]",
        ("  1.0000E+00 1 cm radius for plane-parallel models" if pp else f"  {model.R1:10.4E} Radius [cm] at Tau(Rosseland)=1.0"),
        f"{f'{lum_lsun:12.5E}' if (lum_lsun >= 1.0e6 or (lum_lsun > 0.0 and lum_lsun < 1.0e-3)) else f'{lum_lsun:12.5f}'} Luminosity [Lsun]"
        + (" FOR A RADIUS OF 1 cm!" if pp else ""),
        f"  {model.alpha_mlt:4.2f} {NU_MLT:4.2f} {Y_MLT:5.3f} 0.00 are the convection parameters: alpha, nu, y and beta",
        (
            f"  {ab.x_mass:7.5f} {ab.y_mass:7.5f} {ab.z_mass:8.2E} are X, Y and Z, "
            f"12C/13C={'89 (=solar)' if abs(ab.c12_c13 - 89.0) < 0.05 else f'{ab.c12_c13:g}'}"
        ),
        "Logarithmic chemical number abundances, H always 12.00",
    ]

    # 92 elemental logarithmic abundances (Z = 1..92), 10 per line
    for start_z in range(1, 93, 10):
        end_z = min(start_z + 10, 93)
        row = "".join(f"{max(float(ab.log_eps[z]), -99.0):7.2f}" for z in range(start_z, end_z))
        lines.append(row)

    n56 = len(MARCS_LG_TAUR)
    lines.append(f"{n56:4d} Number of depth points")
    lines.append("Model structure")

    # Reuse precomputed tau_500 when present and matching length; else integrate d(tau_Ross)
    nd72 = len(model.T)
    tau_500_existing = getattr(model, "tau_500", None)
    if tau_500_existing is not None and len(tau_500_existing) == nd72:
        tau5_72 = np.asarray(tau_500_existing, dtype=np.float64)
    else:
        wl_500 = np.array([500.0], dtype=np.float64)
        chi5_vol = np.empty(nd72, dtype=np.float64)
        for k in range(nd72):
            kap5, sig5 = compute_continuum_opacity(wl_500, model.eos_states[k])
            chi5_vol[k] = float(kap5[0] + sig5[0])
        g5 = chi5_vol / np.maximum(model.rho * model.chi_ross, 1.0e-35)
        tau5_72 = np.empty(nd72, dtype=np.float64)
        tau5_72[0] = model.tau_ross[0] * g5[0]
        for k in range(1, nd72):
            tau5_72[k] = tau5_72[k - 1] + 0.5 * (g5[k - 1] + g5[k]) * (model.tau_ross[k] - model.tau_ross[k - 1])
    lg_tau5_72 = np.log10(np.maximum(tau5_72, 1.0e-30))

    area_72 = 1.0 if pp else (model.R1 / model.r) ** 2
    fconv_frac_72 = np.clip(model.F_conv_layer / (flux * area_72), 0.0, 1.0)

    # Monotone PCHIP interpolation from Nd-layer log10(tau_Ross) onto standard 56-point MARCS grid
    x72 = model.log_tau_ross
    x56 = MARCS_LG_TAUR
    T_56 = np.maximum(PchipInterpolator(x72, model.T)(x56), 100.0)
    Pg_56 = np.exp(PchipInterpolator(x72, np.log(np.maximum(model.P_gas, 1.0e-30)))(x56))
    lg_tau5_56 = PchipInterpolator(x72, lg_tau5_72)(x56)
    r_56 = PchipInterpolator(x72, model.r)(x56)
    depth_56 = model.R1 - r_56
    depth_56[40] = 0.0
    Prad_56 = np.exp(PchipInterpolator(x72, np.log(np.maximum(model.P_rad, 1.0e-30)))(x56))
    chi_ross_56 = np.exp(PchipInterpolator(x72, np.log(np.maximum(model.chi_ross, 1.0e-30)))(x56))
    # Official MARCS RHOX = P_tot / g_surf (includes P_rad / g_surf in uppermost layers)
    rhox_56 = (Pg_56 + Prad_56) / g_surf
    vconv_56 = np.maximum(PchipInterpolator(x72, model.v_conv_layer)(x56), 0.0)
    fconv_frac_56 = np.clip(PchipInterpolator(x72, fconv_frac_72)(x56), 0.0, 1.0)

    # Solve exact EOS & molecular equilibria at each of the 56 MARCS depth points (deep -> surface)
    eos = EOSSolver(ab)
    eos_56: List[EOSState] = [None] * n56  # type: ignore
    for i in range(n56 - 1, -1, -1):
        st = eos.solve(float(T_56[i]), float(Pg_56[i]), with_thermo=False)
        if not st.converged:
            eos._warm_x = None
            eos._warm_T = None
            eos._warm_P = None
            st = eos.solve(float(T_56[i]), float(Pg_56[i]), with_thermo=False, x_init=None)
        eos_56[i] = st
    still_bad = [i + 1 for i, st in enumerate(eos_56) if not st.converged]
    if still_bad:
        raise RuntimeError(f"[MARCS] EOS re-solve failed to converge at {len(still_bad)}/56 output depth(s): k={still_bad}")

    # Structure Table 1
    lines.append(" k lgTauR  lgTau5    Depth     T        Pe          Pg         Prad       Pturb")
    for i in range(n56):
        k = i + 1
        lines.append(
            f"{k:3d}{float(x56[i]):6.2f}{float(lg_tau5_56[i]):8.4f}{float(depth_56[i]):11.3E}"
            f"{float(T_56[i]):8.1f}{float(eos_56[i].P_e):12.4E}{float(Pg_56[i]):12.4E}"
            f"{float(Prad_56[i]):12.4E}{0.0:12.4E}"
        )

    # Structure Table 2
    lines.append(" k lgTauR    KappaRoss   Density   Mu      Vconv   Fconv/F      RHOX")
    for i in range(n56):
        k = i + 1
        lines.append(
            f"{k:3d}{float(x56[i]):6.2f}{float(chi_ross_56[i]):12.4E}{float(eos_56[i].rho):12.4E}"
            f"{float(eos_56[i].mu):6.3f}{float(vconv_56[i]):11.3E}{float(fconv_frac_56[i]):8.5f}"
            f"{float(rhox_56[i]):14.6E}"
        )

    # Assorted logarithmic partial pressures (3 blocks x 56 rows)
    lines.append("Assorted logarithmic partial pressures")

    p_sum32 = np.zeros(n56, dtype=np.float64)
    lines.append(" k  lgPgas   H I    H-     H2     H2+    H2O    OH     CH     CO     CN     C2  ")
    for i in range(n56):
        st = eos_56[i]
        cols = []
        for sp in _BLOCK1_SPECS:
            pv = _species_partial_pressure(st, sp)
            p_sum32[i] += pv
            cols.append(_fmt_log_p(pv))
        lines.append(f"{i + 1:3d}{math.log10(float(Pg_56[i])):7.3f}" + "".join(cols))

    lines.append(" k    N2     O2     NO     NH     TiO   C2H2    HCN    C2H    HS     SiH    C3H")
    for i in range(n56):
        st = eos_56[i]
        cols = []
        for sp in _BLOCK2_SPECS:
            pv = _species_partial_pressure(st, sp)
            p_sum32[i] += pv
            cols.append(_fmt_log_p(pv))
        lines.append(f"{i + 1:3d}" + "".join(cols))

    lines.append(" k    C3     CS     SiC   SiC2    NS     SiN    SiO    SO     S2     SiS   Other")
    for i in range(n56):
        st = eos_56[i]
        cols = []
        for sp in _BLOCK3_SPECS:
            pv = _species_partial_pressure(st, sp)
            p_sum32[i] += pv
            cols.append(_fmt_log_p(pv))
        p_other = max(float(Pg_56[i]) - float(st.P_e) - float(p_sum32[i]), 1.0e-30)
        cols.append(_fmt_log_p(p_other))
        lines.append(f"{i + 1:3d}" + "".join(cols))

    with open(output_path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return output_path


def _require_valid(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def parse_and_validate_marcs(path: str) -> Dict[str, object]:
    """Parse a MARCS .mod file and validate headers, 92 abundances, structure tables, and partial pressures."""
    with open(path, "r", encoding="ascii") as f:
        raw_lines = [ln.rstrip("\r\n") for ln in f]

    _require_valid(any("Teff [K]" in ln for ln in raw_lines[:10]), "Missing Teff [K] header")
    _require_valid(any("Flux [erg/cm2/s]" in ln for ln in raw_lines[:10]), "Missing Flux header")
    _require_valid(any("Surface gravity [cm/s2]" in ln for ln in raw_lines[:10]), "Missing Surface gravity header")
    _require_valid(any("Microturbulence parameter" in ln for ln in raw_lines[:10]), "Missing Microturbulence header")
    _require_valid(any(("Mass [Msun]" in ln or "No mass for plane-parallel" in ln) for ln in raw_lines[:10]), "Missing Mass header")
    _require_valid(any(("Radius [cm]" in ln or "radius for plane-parallel" in ln) for ln in raw_lines[:12]), "Missing Radius header")
    _require_valid(any("Luminosity [Lsun]" in ln for ln in raw_lines[:12]), "Missing Luminosity header")

    ab_idx = next((i for i, ln in enumerate(raw_lines) if ln.startswith("Logarithmic chemical number abundances")), None)
    if ab_idx is None:
        raise ValueError("Missing abundance header")
    abund_vals: List[float] = []
    idx = ab_idx + 1
    while idx < len(raw_lines) and "Number of depth points" not in raw_lines[idx]:
        abund_vals.extend(_parse_float_tokens(raw_lines[idx]))
        idx += 1
    _require_valid(len(abund_vals) == 92, f"Expected 92 abundances, got {len(abund_vals)}")
    _require_valid(abs(abund_vals[0] - 12.0) < 1e-6, f"Expected H=12.00, got {abund_vals[0]}")
    _require_valid(idx < len(raw_lines), "Missing 'Number of depth points' line")

    nd_toks = raw_lines[idx].split()
    _require_valid(len(nd_toks) >= 1, f"Malformed 'Number of depth points' line: {raw_lines[idx]}")
    n_depths = int(nd_toks[0])
    _require_valid(n_depths == 56, f"Expected 56 MARCS depth points, got {n_depths}")

    t1_hdr = next((i for i, ln in enumerate(raw_lines) if "lgTau5" in ln and "Depth" in ln), None)
    if t1_hdr is None:
        raise ValueError("Missing Structure Table 1 header")
    _require_valid(len(raw_lines) >= t1_hdr + 1 + n_depths, "Truncated MARCS Structure Table 1 rows")
    t1_rows = [_parse_float_tokens(ln) for ln in raw_lines[t1_hdr + 1 : t1_hdr + 1 + n_depths]]
    _require_valid(
        len(t1_rows) == n_depths and all(len(r) == 9 and bool(np.all(np.isfinite(r))) for r in t1_rows),
        "Malformed or non-finite MARCS Structure Table 1 row",
    )
    t1 = np.array(t1_rows, dtype=np.float64)
    _require_valid(bool(np.all(np.diff(t1[:, 1]) > 0.0)), "MARCS lgTauR is not strictly increasing")
    _require_valid(bool(np.all(np.diff(t1[:, 2]) > 0.0)), "MARCS lgTau5 is not strictly increasing")
    _require_valid(bool(np.all(np.diff(t1[:, 3]) > 0.0)), "MARCS Depth is not strictly increasing")
    _require_valid(bool(np.all(t1[:, 6] > 0.0)), "MARCS Pg must be strictly positive")
    _require_valid(bool(np.all(np.diff(t1[:, 6] + t1[:, 7] + t1[:, 8]) > 0.0)), "MARCS Ptot is not strictly increasing")

    t2_hdr = t1_hdr + 1 + n_depths
    _require_valid(t2_hdr < len(raw_lines), "Truncated MARCS file before Structure Table 2 header")
    _require_valid("KappaRoss" in raw_lines[t2_hdr] and "RHOX" in raw_lines[t2_hdr], "Missing Structure Table 2 header")
    _require_valid(len(raw_lines) >= t2_hdr + 1 + n_depths, "Truncated MARCS Structure Table 2 rows")
    t2_rows = [_parse_float_tokens(ln) for ln in raw_lines[t2_hdr + 1 : t2_hdr + 1 + n_depths]]
    _require_valid(
        len(t2_rows) == n_depths and all(len(r) == 8 and bool(np.all(np.isfinite(r))) for r in t2_rows),
        "Malformed or non-finite MARCS Structure Table 2 row",
    )
    t2 = np.array(t2_rows, dtype=np.float64)
    _require_valid(
        bool(np.all(t2[:, 2] > 0.0) and np.all(t2[:, 3] > 0.0) and np.all(t2[:, 4] > 0.0)),
        "MARCS KappaRoss, Density, and Mu must be strictly positive",
    )
    _require_valid(bool(np.all(np.diff(t2[:, 7]) > 0.0)), "MARCS RHOX is not strictly increasing")

    pp_idx = t2_hdr + 1 + n_depths
    _require_valid(pp_idx < len(raw_lines), "Truncated MARCS file before partial pressures section")
    _require_valid(raw_lines[pp_idx].startswith("Assorted logarithmic partial pressures"), "Missing partial pressures section")
    pos = pp_idx + 1
    for b_idx in range(3):
        _require_valid(pos < len(raw_lines), f"Truncated MARCS file before partial pressure block {b_idx+1} header")
        hdr = raw_lines[pos]
        _require_valid(hdr.strip().startswith("k"), f"Missing partial pressure block {b_idx+1} header")
        pos += 1
        _require_valid(pos + n_depths <= len(raw_lines), f"Truncated MARCS partial pressure block {b_idx+1} rows")
        rows_b = [_parse_float_tokens(ln) for ln in raw_lines[pos : pos + n_depths]]
        _require_valid(
            len(rows_b) == n_depths and all(len(r) == 12 and bool(np.all(np.isfinite(r))) for r in rows_b),
            f"Malformed or non-finite MARCS partial pressure block {b_idx+1} row",
        )
        pos += n_depths

    return {
        "n_depths": n_depths,
        "lgTauR": t1[:, 1],
        "lgTau5": t1[:, 2],
        "Depth": t1[:, 3],
        "T": t1[:, 4],
        "Pe": t1[:, 5],
        "Pg": t1[:, 6],
        "Prad": t1[:, 7],
        "Pturb": t1[:, 8],
        "KappaRoss": t2[:, 2],
        "Density": t2[:, 3],
        "Mu": t2[:, 4],
        "Vconv": t2[:, 5],
        "Fconv_F": t2[:, 6],
        "RHOX": t2[:, 7],
    }
