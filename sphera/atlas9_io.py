"""Standard ATLAS9 model atmosphere writer and structural validator."""

import math
from typing import Dict, List, Optional
import numpy as np

from .constants import PI
from .solar_abundances import DEFAULT_SOLAR_MIXTURE
from .solver import AtmosphereModel


def _fmt_e(val: float, width: int, dec: int) -> str:
    """Format float in Fortran 1PEw.d style guaranteed to stay <= width chars without fusing columns."""
    v = 0.0 if val == 0.0 else float(val)
    if not math.isfinite(v):
        return f"{v:>{width}}"[:width]
    limit = (width - 1) if v >= 0.0 else width
    d = max(int(dec), 0)
    while d > 0 and len(f"{v:.{d}E}") > limit:
        d -= 1
    s = f"{v:.{d}E}"
    if len(s) <= width:
        return s.rjust(width)
    return s[-width:]


ATLAS9_CARD_WIDTH = 80   # Fortran card readers (ATLAS9/SYNTHE read the TITLE text as A74 after "TITLE ")


def _solar_tag(ab) -> str:
    """``SOL=<table>`` for a non-default solar abundance table (empty for the default GAS07)."""
    mix = getattr(ab, "solar_mixture", DEFAULT_SOLAR_MIXTURE)
    return "" if mix == DEFAULT_SOLAR_MIXTURE else f"SOL={ab.solar_label}"


def _atlas9_title(model: AtmosphereModel) -> str:
    """TITLE card that never exceeds 80 columns.

    Fields are added in priority order: the abundance parameters ([O/M] only when it differs from [A/M], i.e. when
    o_m was set explicitly), CONV/NOCONV, SOL=<table> (non-default solar table), then the flux (F) and
    flux-divergence (D) accuracy. A field that would push the card past column 80 is left out; F and D are always in
    the MARCS .mod header (line 2) and the run log. A converged model (F and D below 10 %) always fits every field
    unless [O/M] is shown; with the longest solar label (SOL=AGSS09) the card is then exactly 80 columns."""
    ab = model.abund
    title = f"TITLE SPHERA [M/H]={ab.m_h:+.2f} [A/M]={ab.alpha_m:+.2f} [C/M]={ab.c_m:+.2f}"
    o_txt = f"{ab.o_m:+.2f}"
    if o_txt != f"{ab.alpha_m:+.2f}":   # shown only when it would print a value different from [A/M]
        title += f" [O/M]={o_txt}"
    fields = [
        "CONV" if model.converged else "NOCONV",
        _solar_tag(ab),
        f"F={model.max_flux_err_pct:.2f}%",
        f"D={model.max_div_err_pct:.2f}%",
    ]
    for field in fields:
        if field and len(title) + 1 + len(field) <= ATLAS9_CARD_WIDTH:
            title += " " + field
    return title[:ATLAS9_CARD_WIDTH]


def write_atlas9_model(model: AtmosphereModel, output_path: str) -> str:
    """Write a converged AtmosphereModel to disk in standard ATLAS9 (.atm/.dat) format."""
    ab = model.abund
    lines: List[str] = []

    lines.append(f"TEFF {model.teff:7.0f}.  GRAVITY {model.logg:8.5f} LTE ")
    lines.append(_atlas9_title(model))
    lines.append("OPACITY IFOP 1 1 1 1 1 1 1 1 1 1 1 1 1 0 1 0 0 0 0 0")
    lines.append(f"CONVECTION ON   {model.alpha_mlt:4.2f} TURBULENCE OFF  0.00  0.00  0.00  0.00")
    if 1.0e-4 <= ab.atlas_scale < 100.0:
        atlas_scale_eff = float(ab.atlas_scale)
        scale_shift = 0.0
    else:
        atlas_scale_eff = 1.0
        scale_shift = math.log10(max(float(ab.atlas_scale), 1.0e-30))
    lines.append(
        f"ABUNDANCE SCALE  {atlas_scale_eff:9.5f} ABUNDANCE CHANGE 1 {ab.num_frac[1]:7.5f} 2 {ab.num_frac[2]:7.5f}"
    )

    # Elements Z = 3..99 in rows of 6 (final row Z = 99)
    for start_z in range(3, 100, 6):
        end_z = min(start_z + 6, 100)
        row = " ABUNDANCE CHANGE"
        for z in range(start_z, end_z):
            raw_chg = float(ab.atlas_change[z])
            if raw_chg <= -90.0:
                val = -20.0
            else:
                val = max(min(raw_chg + scale_shift, 99.99), -20.0)
            row += f"{z:3d}{val:7.2f}"
        lines.append(row)

    nd = len(model.T)
    lines.append(f"READ DECK6 {nd} RHOX,T,P,XNE,ABROSS,ACCRAD,VTURB,FLXCNV,VCONV,VELSND")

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

    with open(output_path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return output_path


def _require_valid(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def parse_and_validate_atlas9(path: str, expected_layers: Optional[int] = None) -> Dict[str, object]:
    """Parse an ATLAS9 file and validate header, abundance cards, and DECK6 rows."""
    with open(path, "r", encoding="ascii") as f:
        raw_lines = [ln.rstrip("\r\n") for ln in f]

    _require_valid(any(ln.startswith("TEFF") and "GRAVITY" in ln for ln in raw_lines), "Missing TEFF/GRAVITY line")
    _require_valid(any("OPACITY IFOP" in ln for ln in raw_lines), "Missing OPACITY IFOP line")
    _require_valid(any("ABUNDANCE SCALE" in ln for ln in raw_lines), "Missing ABUNDANCE SCALE line")

    deck_idx = None
    for i, ln in enumerate(raw_lines):
        if ln.startswith("READ DECK6"):
            deck_idx = i
            break
    if deck_idx is None:
        raise ValueError("Missing READ DECK6 header")
    deck_toks = raw_lines[deck_idx].split()
    _require_valid(len(deck_toks) >= 3, f"Malformed READ DECK6 header: {raw_lines[deck_idx]}")
    n_layers = int(deck_toks[2])
    if expected_layers is not None:
        _require_valid(n_layers == expected_layers, f"Expected {expected_layers} layers, got {n_layers}")
    else:
        _require_valid(n_layers >= 2, f"Expected >= 2 layers, got {n_layers}")
    _require_valid(len(raw_lines) >= deck_idx + 1 + n_layers, f"Truncated DECK6 block: expected {n_layers} rows")

    rows = []
    for ln in raw_lines[deck_idx + 1 : deck_idx + 1 + n_layers]:
        vals = [float(x) for x in ln.split()]
        _require_valid(len(vals) == 10, f"Expected 10 DECK6 columns, got {len(vals)} in: {ln}")
        _require_valid(bool(np.all(np.isfinite(vals))), f"Non-finite value in row: {ln}")
        rows.append(vals)

    arr = np.array(rows, dtype=np.float64)
    _require_valid(bool(np.all(np.diff(arr[:, 0]) > 0.0)), "RHOX is not strictly increasing!")
    _require_valid(bool(np.all(np.diff(arr[:, 2]) > 0.0)), "Gas pressure P is not strictly increasing!")
    _require_valid(
        bool(np.all(arr[:, 1] > 0.0) and np.all(arr[:, 3] > 0.0) and np.all(arr[:, 4] > 0.0)),
        "T, XNE, and ABROSS must be strictly positive",
    )

    footer = raw_lines[deck_idx + 1 + n_layers :]
    _require_valid(any(ln.startswith("PRADK") for ln in footer), "Missing PRADK footer")
    _require_valid(any("BEGIN" in ln and "COMPLETED" in ln for ln in footer), "Missing BEGIN ... COMPLETED footer")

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
