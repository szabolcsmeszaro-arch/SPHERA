"""Published solar abundance tables that SPHERA models can be computed with.

Every table holds log eps(X) = log10(N_X / N_H) + 12 for Z = 1..92 (NaN where the table gives no value: Tc, Pm and
the short-lived elements Po..Ac, Pa). The values were transcribed from the original publications and cross-checked
against independent machine-readable copies (see ``SOLAR_MIXTURES[...].reference``).

Adoption rule, the same for every table (the usual convention for model atmospheres, e.g. MARCS, Korg):
the paper's present-day solar *photospheric* value where it gives one, including indirect values in brackets
(helioseismology, solar wind, corona, sunspots: He, Ne, Ar, Kr, Xe, ...) and values the paper marks as less
accurate; otherwise (no photospheric value, or only an upper limit) the paper's meteoritic (CI chondrite) value on
the astronomical scale. Exceptions, which follow the paper itself:

* ``l03``: Lodders (2003) tabulates one "recommended" column, chosen element by element from spectroscopy, CI
  chondrites or their average; that column is used as published (it has, e.g., the meteoritic Li = 3.28).
* ``mb22``: Magg et al. (2022) give new photospheric values only for C..Ni; the other elements (H, He, Li, Be, B,
  Cu..U) are taken from Bergemann, Lodders & Palme (2025), as in the Korg spectral-synthesis code.
"""

from dataclasses import dataclass
import re
from typing import Dict, Tuple

import numpy as np

NaN = float("nan")

DEFAULT_SOLAR_MIXTURE = "gas07"


@dataclass(frozen=True)
class SolarMixture:
    """One published solar abundance table."""

    key: str          # name used in SPHERA (e.g. "agss09")
    label: str        # short label printed in logs and file headers (e.g. "AGSS09")
    year: int
    reference: str    # full reference and the table used
    notes: str        # what is special about this table
    values: Tuple[float, ...]   # log eps for Z = 1..92 (NaN = not given)


_VALUES: Dict[str, Tuple[float, ...]] = {
    "ag89": (
         12.00,  10.99,   1.16,   1.15,   2.60,   8.56,   8.05,   8.93,   4.56,   8.09,  # 1..10
          6.33,   7.58,   6.47,   7.55,   5.45,   7.21,   5.50,   6.56,   5.12,   6.36,  # 11..20
          3.10,   4.99,   4.00,   5.67,   5.39,   7.67,   4.92,   6.25,   4.21,   4.60,  # 21..30
          2.88,   3.41,   2.37,   3.35,   2.63,   3.23,   2.60,   2.90,   2.24,   2.60,  # 31..40
          1.42,   1.92,    NaN,   1.84,   1.12,   1.69,   0.94,   1.86,   1.66,   2.00,  # 41..50
          1.00,   2.24,   1.51,   2.23,   1.12,   2.13,   1.22,   1.55,   0.71,   1.50,  # 51..60
           NaN,   1.00,   0.51,   1.12,  -0.10,   1.10,   0.26,   0.93,   0.00,   1.08,  # 61..70
          0.76,   0.88,   0.13,   1.11,   0.27,   1.45,   1.35,   1.80,   1.01,   1.09,  # 71..80
          0.90,   1.85,   0.71,    NaN,    NaN,    NaN,    NaN,    NaN,    NaN,   0.12,  # 81..90
           NaN,  -0.49,  # 91..92
    ),
    "gs98": (
         12.00,  10.93,   1.10,   1.40,   2.55,   8.52,   7.92,   8.83,   4.56,   8.08,  # 1..10
          6.33,   7.58,   6.47,   7.55,   5.45,   7.33,   5.50,   6.40,   5.12,   6.36,  # 11..20
          3.17,   5.02,   4.00,   5.67,   5.39,   7.50,   4.92,   6.25,   4.21,   4.60,  # 21..30
          2.88,   3.41,   2.37,   3.41,   2.63,   3.31,   2.60,   2.97,   2.24,   2.60,  # 31..40
          1.42,   1.92,    NaN,   1.84,   1.12,   1.69,   0.94,   1.77,   1.66,   2.00,  # 41..50
          1.00,   2.24,   1.51,   2.17,   1.13,   2.13,   1.17,   1.58,   0.71,   1.50,  # 51..60
           NaN,   1.01,   0.51,   1.12,  -0.10,   1.14,   0.26,   0.93,   0.00,   1.08,  # 61..70
          0.06,   0.88,  -0.13,   1.11,   0.28,   1.45,   1.35,   1.80,   1.01,   1.13,  # 71..80
          0.90,   1.95,   0.71,    NaN,    NaN,    NaN,    NaN,    NaN,    NaN,   0.09,  # 81..90
           NaN,  -0.50,  # 91..92
    ),
    "l03": (
         12.00, 10.899,   3.28,   1.41,   2.78,   8.39,   7.83,   8.69,   4.46,   7.87,  # 1..10
          6.30,   7.55,   6.46,   7.54,   5.46,   7.19,   5.26,   6.55,   5.11,   6.34,  # 11..20
          3.07,   4.92,   4.00,   5.65,   5.50,   7.47,   4.91,   6.22,   4.26,   4.63,  # 21..30
          3.10,   3.62,   2.32,   3.36,   2.59,   3.28,   2.36,   2.91,   2.20,   2.60,  # 31..40
          1.42,   1.96,    NaN,   1.82,   1.11,   1.70,   1.23,   1.74,   0.80,   2.11,  # 41..50
          1.06,   2.22,   1.54,   2.27,   1.10,   2.18,   1.18,   1.61,   0.78,   1.46,  # 51..60
           NaN,   0.95,   0.52,   1.06,   0.31,   1.13,   0.49,   0.95,   0.11,   0.94,  # 61..70
          0.09,   0.77,  -0.14,   0.65,   0.26,   1.37,   1.35,   1.67,   0.83,   1.16,  # 71..80
          0.81,   2.05,   0.68,    NaN,    NaN,    NaN,    NaN,    NaN,    NaN,   0.09,  # 81..90
           NaN,  -0.49,  # 91..92
    ),
    "ags05": (
         12.00,  10.93,   1.05,   1.38,   2.70,   8.39,   7.78,   8.66,   4.56,   7.84,  # 1..10
          6.17,   7.53,   6.37,   7.51,   5.36,   7.14,   5.50,   6.18,   5.08,   6.31,  # 11..20
          3.05,   4.90,   4.00,   5.64,   5.39,   7.45,   4.92,   6.23,   4.21,   4.60,  # 21..30
          2.88,   3.58,   2.29,   3.33,   2.56,   3.28,   2.60,   2.92,   2.21,   2.59,  # 31..40
          1.42,   1.92,    NaN,   1.84,   1.12,   1.69,   0.94,   1.77,   1.60,   2.00,  # 41..50
          1.00,   2.19,   1.51,   2.27,   1.07,   2.17,   1.13,   1.58,   0.71,   1.45,  # 51..60
           NaN,   1.01,   0.52,   1.12,   0.28,   1.14,   0.51,   0.93,   0.00,   1.08,  # 61..70
          0.06,   0.88,  -0.17,   1.11,   0.23,   1.45,   1.38,   1.64,   1.01,   1.13,  # 71..80
          0.90,   2.00,   0.65,    NaN,    NaN,    NaN,    NaN,    NaN,    NaN,   0.06,  # 81..90
           NaN,  -0.52,  # 91..92
    ),
    "gas07": (
         12.00,  10.93,   1.05,   1.38,   2.70,   8.39,   7.78,   8.66,   4.56,   7.84,  # 1..10
          6.17,   7.53,   6.37,   7.51,   5.36,   7.14,   5.50,   6.18,   5.08,   6.31,  # 11..20
          3.17,   4.90,   4.00,   5.64,   5.39,   7.45,   4.92,   6.23,   4.21,   4.60,  # 21..30
          2.88,   3.58,   2.29,   3.33,   2.56,   3.25,   2.60,   2.92,   2.21,   2.58,  # 31..40
          1.42,   1.92,    NaN,   1.84,   1.12,   1.66,   0.94,   1.77,   1.60,   2.00,  # 41..50
          1.00,   2.19,   1.51,   2.24,   1.07,   2.17,   1.13,   1.70,   0.58,   1.45,  # 51..60
           NaN,   1.00,   0.52,   1.11,   0.28,   1.14,   0.51,   0.93,   0.00,   1.08,  # 61..70
          0.06,   0.88,  -0.17,   1.11,   0.23,   1.25,   1.38,   1.64,   1.01,   1.13,  # 71..80
          0.90,   2.00,   0.65,    NaN,    NaN,    NaN,    NaN,    NaN,    NaN,   0.06,  # 81..90
           NaN,  -0.52,  # 91..92
    ),
    "agss09": (
         12.00,  10.93,   1.05,   1.38,   2.70,   8.43,   7.83,   8.69,   4.56,   7.93,  # 1..10
          6.24,   7.60,   6.45,   7.51,   5.41,   7.12,   5.50,   6.40,   5.03,   6.34,  # 11..20
          3.15,   4.95,   3.93,   5.64,   5.43,   7.50,   4.99,   6.22,   4.19,   4.56,  # 21..30
          3.04,   3.65,   2.30,   3.34,   2.54,   3.25,   2.52,   2.87,   2.21,   2.58,  # 31..40
          1.46,   1.88,    NaN,   1.75,   0.91,   1.57,   0.94,   1.71,   0.80,   2.04,  # 41..50
          1.01,   2.18,   1.55,   2.24,   1.08,   2.18,   1.10,   1.58,   0.72,   1.42,  # 51..60
           NaN,   0.96,   0.52,   1.07,   0.30,   1.10,   0.48,   0.92,   0.10,   0.84,  # 61..70
          0.10,   0.85,  -0.12,   0.85,   0.26,   1.40,   1.38,   1.62,   0.92,   1.17,  # 71..80
          0.90,   1.75,   0.65,    NaN,    NaN,    NaN,    NaN,    NaN,    NaN,   0.02,  # 81..90
           NaN,  -0.54,  # 91..92
    ),
    "l09": (
         12.00, 10.925,   1.10,   1.38,   2.70,   8.39,   7.86,   8.73,   4.56,   8.05,  # 1..10
          6.30,   7.54,   6.47,   7.52,   5.46,   7.14,   5.50,   6.50,   5.12,   6.33,  # 11..20
          3.10,   4.90,   4.00,   5.64,   5.37,   7.45,   4.92,   6.23,   4.21,   4.62,  # 21..30
          2.88,   3.58,   2.32,   3.36,   2.56,   3.28,   2.60,   2.92,   2.21,   2.58,  # 31..40
          1.42,   1.92,    NaN,   1.84,   1.12,   1.66,   0.94,   1.77,   0.78,   2.00,  # 41..50
          1.00,   2.20,   1.57,   2.27,   1.10,   2.17,   1.14,   1.61,   0.76,   1.45,  # 51..60
           NaN,   1.00,   0.52,   1.11,   0.28,   1.13,   0.51,   0.96,   0.14,   0.86,  # 61..70
          0.12,   0.88,  -0.14,   1.11,   0.28,   1.45,   1.38,   1.74,   1.01,   1.19,  # 71..80
          0.95,   2.00,   0.67,    NaN,    NaN,    NaN,    NaN,    NaN,    NaN,   0.08,  # 81..90
           NaN,  -0.52,  # 91..92
    ),
    "aag21": (
         12.00, 10.914,   0.96,   1.38,   2.70,   8.46,   7.83,   8.69,   4.40,   8.06,  # 1..10
          6.22,   7.55,   6.43,   7.51,   5.41,   7.12,   5.31,   6.38,   5.07,   6.30,  # 11..20
          3.14,   4.97,   3.90,   5.62,   5.42,   7.46,   4.94,   6.20,   4.18,   4.56,  # 21..30
          3.02,   3.62,   2.30,   3.34,   2.54,   3.12,   2.32,   2.83,   2.21,   2.59,  # 31..40
          1.47,   1.88,    NaN,   1.75,   0.78,   1.57,   0.96,   1.71,   0.80,   2.02,  # 41..50
          1.01,   2.18,   1.55,   2.22,   1.08,   2.27,   1.11,   1.58,   0.75,   1.42,  # 51..60
           NaN,   0.95,   0.52,   1.08,   0.31,   1.10,   0.48,   0.93,   0.11,   0.85,  # 61..70
          0.10,   0.85,  -0.15,   0.79,   0.26,   1.35,   1.32,   1.61,   0.91,   1.17,  # 71..80
          0.92,   1.95,   0.65,    NaN,    NaN,    NaN,    NaN,    NaN,    NaN,   0.03,  # 81..90
           NaN,  -0.54,  # 91..92
    ),
    "mb22": (
         12.00, 10.922,   1.04,   1.21,   2.70,   8.56,   7.98,   8.77,   4.40,   8.15,  # 1..10
          6.29,   7.55,   6.43,   7.59,   5.41,   7.16,   5.25,   6.50,   5.14,   6.37,  # 11..20
          3.07,   4.94,   3.89,   5.74,   5.52,   7.50,   4.95,   6.24,   4.24,   4.55,  # 21..30
          3.02,   3.62,   2.34,   3.41,   2.65,   3.31,   2.35,   2.93,   2.30,   2.68,  # 31..40
          1.47,   1.88,    NaN,   1.75,   0.78,   1.57,   0.96,   1.77,   0.80,   2.02,  # 41..50
          1.08,   2.23,   1.76,   2.30,   1.12,   2.27,   1.10,   1.58,   0.75,   1.42,  # 51..60
           NaN,   0.95,   0.57,   1.08,   0.31,   1.10,   0.48,   0.93,   0.11,   0.85,  # 61..70
          0.10,   0.86,  -0.11,   0.79,   0.30,   1.36,   1.42,   1.64,   0.91,   1.14,  # 71..80
          0.95,   1.95,   0.70,    NaN,    NaN,    NaN,    NaN,    NaN,    NaN,   0.09,  # 81..90
           NaN,  -0.50,  # 91..92
    ),
    "blp25": (
         12.00, 10.922,   1.04,   1.21,   2.70,   8.51,   7.94,   8.76,   4.40,   8.15,  # 1..10
          6.29,   7.58,   6.43,   7.56,   5.44,   7.16,   5.43,   6.50,   5.09,   6.35,  # 11..20
          3.13,   4.97,   3.89,   5.74,   5.52,   7.51,   4.95,   6.24,   4.24,   4.55,  # 21..30
          3.02,   3.62,   2.34,   3.41,   2.65,   3.31,   2.35,   2.93,   2.30,   2.68,  # 31..40
          1.47,   1.88,    NaN,   1.75,   0.78,   1.57,   0.96,   1.77,   0.80,   2.02,  # 41..50
          1.08,   2.23,   1.76,   2.30,   1.12,   2.27,   1.10,   1.58,   0.75,   1.42,  # 51..60
           NaN,   0.95,   0.57,   1.08,   0.31,   1.10,   0.48,   0.93,   0.11,   0.85,  # 61..70
          0.10,   0.86,  -0.11,   0.79,   0.30,   1.36,   1.42,   1.64,   0.91,   1.14,  # 71..80
          0.95,   1.95,   0.70,    NaN,    NaN,    NaN,    NaN,    NaN,    NaN,   0.09,  # 81..90
           NaN,  -0.50,  # 91..92
    ),
}

_INFO = {
    "ag89": (
        "AG89", 1989,
        "Anders & Grevesse (1989), Geochim. Cosmochim. Acta 53, 197; Table 2. Checked against the XSPEC 'angr' "
        "table (H..Zn) and the Kurucz ATLAS9 grids.",
        "Photospheric Fe = 7.67 (the solar Fe value of the time, 0.16 dex above the meteoritic 7.51). The "
        "abundance set of the Kurucz (1993) ATLAS9 grids, which differ only in K, Zr, In, Tb and U.",
    ),
    "gs98": (
        "GS98", 1998,
        "Grevesse & Sauval (1998), Space Sci. Rev. 85, 161; Table 1. Checked against the XSPEC 'grsa' table "
        "(H..Zn) and the Castelli & Kurucz (2003) ATLAS9 ODFNEW grids.",
        "Standard high-metallicity mixture (Z/X = 0.023); the composition of the Castelli & Kurucz (2003) "
        "ATLAS9 grids (which use the meteoritic Tb).",
    ),
    "l03": (
        "L03", 2003,
        "Lodders (2003), ApJ 591, 1220; Table 1, column 1 (recommended). Checked against the XSPEC 'lodd' table "
        "(H..Zn) and the table's own N(El) column.",
        "Recommended values as tabulated, chosen element by element from spectroscopy or CI chondrites "
        "(Li = 3.28 is the meteoritic value; He = 10.899).",
    ),
    "ags05": (
        "AGS05", 2005,
        "Asplund, Grevesse & Sauval (2005), ASP Conf. Ser. 336, 25 (astro-ph/0410214); Table 1.",
        "First 3D-based CNO revision (low-Z solar mixture, Z/X = 0.0165).",
    ),
    "gas07": (
        "GAS07", 2007,
        "Grevesse, Asplund & Sauval (2007), Space Sci. Rev. 130, 105; Table 1. Identical to the tables in "
        "Korg and PySME.",
        "The composition of the MARCS 2008 model grid (Gustafsson et al. 2008); SPHERA's default.",
    ),
    "agss09": (
        "AGSS09", 2009,
        "Asplund, Grevesse, Sauval & Scott (2009), ARA&A 47, 481; Table 1. Identical to the tables in Korg, "
        "PySME and XSPEC 'aspl' (H..Zn).",
        "The most widely used solar reference of the 2010s.",
    ),
    "l09": (
        "L09", 2009,
        "Lodders, Palme & Gail (2009), Landolt-Boernstein New Series VI/4B, Chap. 4.4 (arXiv:0901.1149); "
        "Table 4. Checked against the XSPEC 'lpgp' table (H..Zn).",
        "Photospheric values from the cosmochemistry compilation (He = 10.925).",
    ),
    "aag21": (
        "AAG21", 2021,
        "Asplund, Amarsi & Grevesse (2021), A&A 653, A141; Table 2. Identical to the table in Korg.",
        "3D non-LTE re-analysis of all elements (Z/X = 0.0187); helioseismic He = 10.914.",
    ),
    "mb22": (
        "MB22", 2022,
        "Magg et al. (2022), A&A 661, A140; Table 5 (photospheric, C..Ni). Other elements from Bergemann, "
        "Lodders & Palme (2025), as in Korg.",
        "3D/1D non-LTE values with higher C, N, O, Si (Z/X = 0.0225).",
    ),
    "blp25": (
        "BLP25", 2025,
        "Bergemann, Lodders & Palme (2025), 'The Chemical Composition of the Sun', Encyclopedia of Astrophysics "
        "(Elsevier); machine-readable Table 1, doi:10.5281/zenodo.14988840. Identical to the table in Korg.",
        "Solar convection-zone (mainly photospheric) values, CI chondrites where no solar value exists; "
        "the Korg default.",
    ),
}

SOLAR_MIXTURES: Dict[str, SolarMixture] = {
    key: SolarMixture(key, info[0], info[1], info[2], info[3], _VALUES[key]) for key, info in _INFO.items()
}

# Accepted spellings (case, spaces, '-', '_' and '+' are ignored): the key, the label, and author/year names.
_ALIASES = {
    "ag89": ("andersgrevesse1989", "anders1989", "angr"),
    "gs98": ("grevessesauval1998", "grevesse1998", "grsa"),
    "l03": ("lodders2003", "lodd"),
    "ags05": ("asplund2005", "asplundgrevessesauval2005"),
    "gas07": ("grevesse2007", "grevesseasplundsauval2007", "marcs", "marcs2008"),
    "agss09": ("asplund2009", "a09", "aspl"),
    "l09": ("lodders2009", "lodderspalmegail2009", "lpg09", "lpgp"),
    "aag21": ("asplund2021", "asplundamarsigrevesse2021", "a21", "asplund2020"),
    "mb22": ("magg2022", "magg22"),
    "blp25": ("bergemann2025", "bergemannlodderspalme2025", "lbp25", "lodders2025", "korg"),
}
_LOOKUP: Dict[str, str] = {}
for _key, _names in _ALIASES.items():
    for _n in (_key, SOLAR_MIXTURES[_key].label) + _names:
        _LOOKUP[re.sub(r"[\s_\-+]", "", _n.lower())] = _key


def resolve_solar_mixture(name: str = DEFAULT_SOLAR_MIXTURE) -> str:
    """Return the SPHERA key (e.g. ``"agss09"``) of a solar abundance table given by key, label or author/year."""
    if name is None:
        return DEFAULT_SOLAR_MIXTURE
    if not isinstance(name, str):
        raise TypeError(f"solar_abundances must be a string, got {type(name).__name__}.")
    key = _LOOKUP.get(re.sub(r"[\s_\-+]", "", name.lower()))
    if key is None:
        raise ValueError(
            f"Unknown solar abundance table {name!r}. Available: "
            + ", ".join(f"{k!r} ({m.label})" for k, m in SOLAR_MIXTURES.items())
        )
    return key


def solar_log_eps(name: str = DEFAULT_SOLAR_MIXTURE) -> np.ndarray:
    """Solar log eps indexed by Z (shape 100, index 0 unused); -99.0 where the table gives no value."""
    vals = np.asarray(SOLAR_MIXTURES[resolve_solar_mixture(name)].values, dtype=np.float64)
    out = np.full(100, -99.0, dtype=np.float64)
    out[1:93] = np.where(np.isfinite(vals), vals, -99.0)
    return out


def describe_solar_mixtures() -> str:
    """Text table of the available solar abundance tables (key, label, year, C, O, Fe, reference)."""
    lines = [f"{'key':<7} {'label':<7} {'C':>5} {'N':>5} {'O':>5} {'Fe':>5}  reference"]
    for k, m in SOLAR_MIXTURES.items():
        v = m.values
        lines.append(f"{k:<7} {m.label:<7} {v[5]:5.2f} {v[6]:5.2f} {v[7]:5.2f} {v[25]:5.2f}  {m.reference.split(';')[0]}")
    return "\n".join(lines)
