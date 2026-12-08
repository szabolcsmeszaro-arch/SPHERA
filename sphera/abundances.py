"""Solar reference abundances (Grevesse, Asplund & Sauval 2007) and abundance scaling."""

from dataclasses import dataclass, field
import math
from typing import Dict, Optional
import numpy as np

# Solar isotopic ratios & Ti isotopic fractions (Grevesse et al. 2007; Asplund et al. 2009; IUPAC)
SOLAR_C12_C13 = 89.0
SOLAR_O16_O18 = 500.0
SOLAR_TI_ISOTOPES: Dict[int, float] = {
    46: 0.0825,
    47: 0.0744,
    48: 0.7372,
    49: 0.0541,
    50: 0.0518,
}

# Alpha elements per MARCS (Gustafsson et al. 2008, Section 4, p. 955)
ALPHA_ELEMENTS = frozenset({8, 10, 12, 14, 16, 18, 20, 22})

# Standard atomic weights (amu) for Z = 1..99 (index 0 unused)
ATOMIC_WEIGHTS = np.array([
    0.0,
    1.00794, 4.002602, 6.941, 9.012182, 10.811, 12.0107, 14.0067, 15.9994, 18.998403, 20.1797,
    22.989769, 24.3050, 26.981539, 28.0855, 30.973762, 32.065, 35.453, 39.948, 39.0983, 40.078,
    44.955912, 47.867, 50.9415, 51.9961, 54.938045, 55.845, 58.933195, 58.6934, 63.546, 65.38,
    69.723, 72.64, 74.92160, 78.96, 79.904, 83.798, 85.4678, 87.62, 88.90585, 91.224,
    92.90638, 95.96, 98.0, 101.07, 102.90550, 106.42, 107.8682, 112.411, 114.818, 118.710,
    121.760, 127.60, 126.90447, 131.293, 132.90545, 137.327, 138.90547, 140.116, 140.90765, 144.242,
    145.0, 150.36, 151.964, 157.25, 158.92535, 162.500, 164.93032, 167.259, 168.93421, 173.054,
    174.9668, 178.49, 180.94788, 183.84, 186.207, 190.23, 192.217, 195.084, 196.96657, 200.59,
    204.3833, 207.2, 208.98040, 209.0, 210.0, 222.0, 223.0, 226.0, 227.0, 232.03806,
    231.03588, 238.02891, 237.0, 244.0, 243.0, 247.0, 247.0, 251.0, 252.0,
], dtype=np.float64)

# Solar photospheric/meteoritic abundances (log10(N_Z / N_H) + 12)
# Grevesse, Asplund, & Sauval (2007), Space Sci. Rev. 130, 105 (used in MARCS 2008)
SOLAR_LOG_EPS = np.array([
    -99.0,
    12.00, 10.93,  1.05,  1.38,  2.70,  8.39,  7.78,  8.66,  4.56,  7.84,  # 1..10
     6.17,  7.53,  6.37,  7.51,  5.36,  7.14,  5.50,  6.18,  5.08,  6.31,  # 11..20
     3.17,  4.90,  4.00,  5.64,  5.39,  7.45,  4.92,  6.23,  4.21,  4.60,  # 21..30
     2.88,  3.58,  2.29,  3.33,  2.56,  3.25,  2.60,  2.92,  2.21,  2.58,  # 31..40
     1.42,  1.92, -99.0,  1.84,  1.12,  1.66,  0.94,  1.77,  1.60,  2.00,  # 41..50
     1.00,  2.19,  1.51,  2.24,  1.07,  2.17,  1.13,  1.70,  0.58,  1.45,  # 51..60
    -99.0,  1.00,  0.52,  1.11,  0.28,  1.14,  0.51,  0.93,  0.00,  1.08,  # 61..70
     0.06,  0.88, -0.17,  1.11,  0.23,  1.25,  1.38,  1.64,  1.01,  1.13,  # 71..80
     0.90,  2.00,  0.65, -99.0, -99.0, -99.0, -99.0, -99.0, -99.0,  0.06,  # 81..90
    -99.0, -0.52, -99.0, -99.0, -99.0, -99.0, -99.0, -99.0, -99.0,        # 91..99
], dtype=np.float64)


@dataclass
class AbundanceTable:
    """Chemical composition arrays indexed by atomic number Z (1..99)."""

    m_h: float
    alpha_m: float
    c_m: float
    o_m: float                   # Effective [O/M] (equals alpha_m unless overridden)
    o_alpha: float               # Effective [O/alpha] = [O/M] - [alpha/M]
    log_eps: np.ndarray          # log10(N_Z / N_H) + 12, shape (100,)
    ratio_to_h: np.ndarray       # N_Z / N_H, shape (100,)
    num_frac: np.ndarray         # N_Z / sum(N_Z'), shape (100,)
    atlas_scale: float           # 10^[M/H]
    atlas_change: np.ndarray     # log10(num_frac) - [M/H] for Z>=3, shape (100,)
    mu_h: float                  # mean atomic mass per H nucleus (amu)
    mu_nuc: float                # mean atomic mass per nucleus (amu)
    x_mass: float                # Hydrogen mass fraction X
    y_mass: float                # Helium mass fraction Y
    z_mass: float                # Metal mass fraction Z
    c_to_o: float                # C/O number ratio
    c12_c13: float = SOLAR_C12_C13
    o16_o18: float = SOLAR_O16_O18
    ti_isotopes: Dict[int, float] = field(default_factory=lambda: dict(SOLAR_TI_ISOTOPES))


def _normalize_ti_isotopes(ti_isotopes: Optional[Dict[int, float]]) -> Dict[int, float]:
    """Validate and normalize Ti isotopic fractions across mass numbers 46..50."""
    if ti_isotopes is None:
        return dict(SOLAR_TI_ISOTOPES)
    raw: Dict[int, float] = {}
    for m in (46, 47, 48, 49, 50):
        v = float(ti_isotopes.get(m, 0.0))
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"ti_isotopes[{m}] must be finite and non-negative, got {v!r}.")
        raw[m] = v
    tot = sum(raw.values())
    if not math.isfinite(tot) or tot <= 0.0:
        raise ValueError("ti_isotopes fractions must have a strictly positive finite sum over mass numbers 46..50.")
    return {m: v / tot for m, v in raw.items()}


def build_abundances(
    m_h: float = 0.0,
    alpha_m: float = 0.0,
    c_m: float = 0.0,
    o_m: Optional[float] = None,
    c12_c13: float = SOLAR_C12_C13,
    o16_o18: float = SOLAR_O16_O18,
    ti_isotopes: Optional[Dict[int, float]] = None,
) -> AbundanceTable:
    """Construct scaled elemental abundances from solar GAS07 composition.

    Oxygen (Z=8) remains in ``ALPHA_ELEMENTS``: when ``o_m`` is ``None``,
    O scales with ``m_h + alpha_m`` (so ``[O/M] = alpha_m`` and ``[O/alpha] = 0``).
    When ``o_m`` is given, O is set directly to ``SOLAR_LOG_EPS[8] + m_h + o_m``,
    changing ``[O/M]`` relative to metallicity while other alpha elements keep
    ``alpha_m`` (yielding ``[O/alpha] = o_m - alpha_m``).
    """
    for lbl, val in (("m_h", m_h), ("alpha_m", alpha_m), ("c_m", c_m)):
        if not math.isfinite(float(val)):
            raise ValueError(f"{lbl} must be finite, got {val!r}.")
    if o_m is not None and not math.isfinite(float(o_m)):
        raise ValueError(f"o_m must be finite, got {o_m!r}.")
    log_eps = SOLAR_LOG_EPS.copy()
    for z in range(3, 100):
        if log_eps[z] <= -90.0:
            continue
        log_eps[z] += m_h
        if z in ALPHA_ELEMENTS:
            log_eps[z] += alpha_m
        if z == 6:
            log_eps[z] += c_m

    if o_m is not None:
        log_eps[8] = SOLAR_LOG_EPS[8] + m_h + float(o_m)

    eff_o_m = float(alpha_m) if o_m is None else float(o_m)
    o_alpha = eff_o_m - float(alpha_m)

    ratio_to_h = np.zeros(100, dtype=np.float64)
    active = log_eps > -90.0
    ratio_to_h[active] = 10.0 ** (log_eps[active] - 12.0)

    total_nuc = float(np.sum(ratio_to_h[1:]))
    num_frac = ratio_to_h / total_nuc

    atlas_change = np.full(100, -99.0, dtype=np.float64)
    for z in range(3, 100):
        if num_frac[z] > 0.0:
            atlas_change[z] = float(np.log10(num_frac[z]) - m_h)

    mu_h = float(np.sum(ATOMIC_WEIGHTS[1:] * ratio_to_h[1:]))
    mu_nuc = mu_h / total_nuc
    x_mass = float(ATOMIC_WEIGHTS[1] * ratio_to_h[1] / mu_h)
    y_mass = float(ATOMIC_WEIGHTS[2] * ratio_to_h[2] / mu_h)
    z_mass = max(0.0, 1.0 - x_mass - y_mass)
    c_to_o = float(ratio_to_h[6] / ratio_to_h[8]) if ratio_to_h[8] > 0.0 else 0.0

    c13_ratio = float(c12_c13)
    o18_ratio = float(o16_o18)
    if not (math.isfinite(c13_ratio) and c13_ratio > 0.0) or not (math.isfinite(o18_ratio) and o18_ratio > 0.0):
        raise ValueError("Isotopic ratios c12_c13 and o16_o18 must be finite and strictly positive.")
    ti_iso_norm = _normalize_ti_isotopes(ti_isotopes)

    return AbundanceTable(
        m_h=float(m_h),
        alpha_m=float(alpha_m),
        c_m=float(c_m),
        o_m=eff_o_m,
        o_alpha=o_alpha,
        log_eps=log_eps,
        ratio_to_h=ratio_to_h,
        num_frac=num_frac,
        atlas_scale=10.0 ** float(m_h),
        atlas_change=atlas_change,
        mu_h=mu_h,
        mu_nuc=mu_nuc,
        x_mass=x_mass,
        y_mass=y_mass,
        z_mass=z_mass,
        c_to_o=c_to_o,
        c12_c13=c13_ratio,
        o16_o18=o18_ratio,
        ti_isotopes=ti_iso_norm,
    )
