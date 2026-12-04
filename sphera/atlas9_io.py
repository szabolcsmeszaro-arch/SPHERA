"""Standard ATLAS9 model atmosphere writer and structural validator."""

from typing import Dict, List, Tuple
import numpy as np

from .constants import PI
from .convection_hse import ALPHA_MLT
from .solver import AtmosphereModel


def _fmt_e(val: float, width: int, dec: int) -> str:
    """Format float in Fortran 1PEw.d style with guaranteed leading space when positive."""
    s = f"{val:.{dec}E}"
    if len(s) < width:
        return s.rjust(width)
    return " " + s


def write_atlas9_model(model: AtmosphereModel, output_path: str) -> str:
    """Write a converged AtmosphereModel to disk in standard ATLAS9 (.atm/.dat) format."""
    ab = model.abund
    lines: List[str] = []

    lines.append(f"TEFF {model.teff:7.0f}.  GRAVITY {model.logg:8.5f} LTE ")
    conv_tag = "CONV" if model.converged else "NOCONV"
    lines.append(
        f"TITLE  SPHERA [M/H]={ab.m_h:+.2f} [A/M]={ab.alpha_m:+.2f} "
        f"[C/M]={ab.c_m:+.2f} [O/M]={ab.o_m:+.2f} {conv_tag} F={model.max_flux_err_pct:.2f}% D={model.max_div_err_pct:.2f}%"
    )
    lines.append("OPACITY IFOP 1 1 1 1 1 1 1 1 1 1 1 1 1 0 1 0 0 0 0 0")
    lines.append(f"CONVECTION ON   {ALPHA_MLT:4.2f} TURBULENCE OFF  0.00  0.00  0.00  0.00")
    lines.append(
        f"ABUNDANCE SCALE  {ab.atlas_scale:9.5f} ABUNDANCE CHANGE 1 {ab.num_frac[1]:7.5f} 2 {ab.num_frac[2]:7.5f}"
    )

    # Elements Z = 3..99 in rows of 6 (final row Z = 99)
    for start_z in range(3, 100, 6):
        end_z = min(start_z + 6, 100)
        row = " ABUNDANCE CHANGE"
        for z in range(start_z, end_z):
            val = max(ab.atlas_change[z], -99.0)
            row += f"{z:3d}{val:7.2f}"
        lines.append(row)

    nd = len(model.T)
    lines.append(f"READ DECK6 {nd:2d} RHOX,T,P,XNE,ABROSS,ACCRAD,VTURB")

    vturb_cms = model.vmicro_kms * 1.0e5
    four_pi = 4.0 * PI
    for k in range(nd):
        rhox_s = _fmt_e(float(model.rhox[k]), 15, 8)
        t_s = f"{float(model.T[k]):9.1f}"
        p_s = _fmt_e(float(model.P_gas[k]), 10, 3)
        ne_s = _fmt_e(float(model.n_e[k]), 10, 3)
        ab_s = _fmt_e(float(model.chi_ross[k]), 10, 3)
        ar_s = _fmt_e(float(model.g_rad[k]), 10, 3)
        vt_s = _fmt_e(vturb_cms, 10, 3)
        fc_s = _fmt_e(float(model.F_conv_layer[k]) / four_pi, 10, 3)
        vc_s = _fmt_e(float(model.v_conv_layer[k]), 10, 3)
        vs_s = _fmt_e(float(model.v_sound[k]), 10, 3)
        lines.append(f"{rhox_s}{t_s}{p_s}{ne_s}{ab_s}{ar_s}{vt_s}{fc_s}{vc_s}{vs_s}")

    lines.append(f"PRADK {model.pradk:10.4E}")
    lines.append(f"BEGIN                    ITERATION {model.n_iterations:3d} COMPLETED")

    with open(output_path, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")
    return output_path


def parse_and_validate_atlas9(path: str) -> Dict[str, object]:
    """Parse an ATLAS9 file and validate header, abundance cards, and 72 DECK6 rows."""
    with open(path, "r", encoding="ascii") as f:
        raw_lines = [ln.rstrip("\r\n") for ln in f]

    assert any(ln.startswith("TEFF") and "GRAVITY" in ln for ln in raw_lines), "Missing TEFF/GRAVITY line"
    assert any("OPACITY IFOP" in ln for ln in raw_lines), "Missing OPACITY IFOP line"
    assert any("ABUNDANCE SCALE" in ln for ln in raw_lines), "Missing ABUNDANCE SCALE line"

    deck_idx = None
    for i, ln in enumerate(raw_lines):
        if ln.startswith("READ DECK6"):
            deck_idx = i
            break
    assert deck_idx is not None, "Missing READ DECK6 header"
    n_layers = int(raw_lines[deck_idx].split()[2])
    assert n_layers == 72, f"Expected 72 layers, got {n_layers}"

    rows = []
    for ln in raw_lines[deck_idx + 1 : deck_idx + 1 + n_layers]:
        vals = [float(x) for x in ln.split()]
        assert len(vals) == 10, f"Expected 10 DECK6 columns, got {len(vals)} in: {ln}"
        assert all(np.isfinite(vals)), f"Non-finite value in row: {ln}"
        rows.append(vals)

    arr = np.array(rows, dtype=np.float64)
    assert np.all(np.diff(arr[:, 0]) > 0.0), "RHOX is not strictly increasing!"
    assert np.all(np.diff(arr[:, 2]) > 0.0), "Gas pressure P is not strictly increasing!"
    assert np.all(arr[:, 1] > 0.0) and np.all(arr[:, 3] > 0.0) and np.all(arr[:, 4] > 0.0)

    footer = raw_lines[deck_idx + 1 + n_layers :]
    assert any(ln.startswith("PRADK") for ln in footer), "Missing PRADK footer"
    assert any("BEGIN" in ln and "COMPLETED" in ln for ln in footer), "Missing BEGIN ... COMPLETED footer"

    return {
        "n_layers": n_layers,
        "rhox": arr[:, 0],
        "T": arr[:, 1],
        "P": arr[:, 2],
        "XNE": arr[:, 3],
        "ABROSS": arr[:, 4],
        "ACCRAD": arr[:, 5],
        "VTURB": arr[:, 6],
        "FLXCNV": arr[:, 7],
        "VCONV": arr[:, 8],
        "VELSND": arr[:, 9],
    }
