"""Automatic box size, grid, layer depths, run times and table ranges for any Teff, log g and mass.

All solar set-up values of the code (box 6 x 6 Mm, from -2.6 to +0.55 Mm, ...) are scaled with the star's
surface pressure scale height H_p = P / (rho g) at tau_Ross = 1 of the 1D reference model (lengths) and with
t_u = H_p / sqrt(P / rho) = sqrt(P / rho) / g (times). Relative to the Sun:

    f_L = H_p / H_p,sun          f_t = t_u / t_u,sun

so the box always spans the same number of scale heights (40 H_p wide, 17.3 H_p deep) and a run covers at least the
same number of dynamical times. Convection does not follow t_u in cool dwarfs: its speed is ~ (F / rho)^(1/3), and
their dense surface moves ~6 times more slowly relative to the sound speed than the Sun's. The automatic run length is
therefore also at least SUN_TURNOVERS estimated convective turnovers of the box, as many as the Sun's 3600 s have
(convective_run_length; until 2026-12-25 only t_u: a 3000 K, log g 5.5 dwarf got 174 s = 0.3 turnovers). The top of the box is automatically where the 1D reference model, continued above its
top (log tau_Ross = -6.9) as an isothermal atmosphere, reaches log tau_Ross = TOP_LOG_TAU = -8: the 3D upper
photosphere is hotter and denser than the 1D model at the same height (its tau is ~1-2 dex larger there), and this
margin lets the 3D model cover the whole depth range of the MARCS/ATLAS9 files of its average (to log tau -6.9).
With TOP_LOG_TAU = -8 the Sun gets z_top ~ 1.15 Mm (before 2026-12: 3.7 H_p = 0.55 Mm, log tau ~ -4). So that the
photosphere keeps its cell size, the grid's stretching above the surface (dz_ratio_top) is by default chosen so
that the layers above z = 0 take as many cells as with the old 0.55 Mm top: only the thin upper layers get
coarser. If the grid has too few vertical cells for that (top cells higher than MAX_DZ_TOP_HP = 0.75 H_p, e.g.
nz < 48 for the Sun), the automatic top is lowered until they are not, with a warning. For the Sun f_L and f_t are
1 to within the accuracy of the 1D reference model. Values set explicitly in RunConfig are used as given (in cm
and s, not scaled).

Strongly curved stars (very low log g): when H_p is not small compared with the radius R1 the box-in-a-star
approximation breaks down. The box is then limited to a width of 0.5 R1 and a depth/height of 0.25 R1 each, with
a warning: such a model runs, but the convection is squeezed into a few scale heights and the results are not
reliable (a global "star-in-a-box" model would be needed).
"""

import dataclasses
import math
from typing import Dict, Tuple

import numpy as np

# np.trapezoid is NumPy >= 2.0; NumPy 1.x only has np.trapz (deprecated in 2.x), so pick whichever exists
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

MM = 1.0e8

# Solar reference values: H_p and t_u at tau_Ross = 1 of the SPHERA 1D solar model used for the default set-up
# (Teff 5777 K, log g 4.44, 1 Msun, solar composition, vmicro 1.5 km/s, R = 20000), computed with surface_scales().
HP_SUN_REF = 15042441.504467744        # [cm]
TU_SUN_REF = 23.370024391162243       # [s]

# convective turnover: depth / v_z,rms with v_z,rms = V_CONV_FRACTION x the rms of (sigma Teff^4 / rho)^(1/3) over the
# depth of the box (developed convection in the 64^3 models: Arcturus 0.49, a 3000 K, log g 5.5 dwarf 0.60)
V_CONV_FRACTION = 0.55
SUN_TURNOVERS = 2.37                   # estimated turnovers of the solar box in its 3600 s
V_CT_SUN_REF = 0.952                   # (sigma Teff^4 / rho)^(1/3) / sqrt(P / rho) at tau_Ross = 1 of the Sun
SIGMA_SB = 5.670374419e-5

# solar set-up values that scale with H_p [cm]
SOLAR_LENGTHS = {
    "Lx": 6.0 * MM, "Ly": 6.0 * MM, "z_bottom": -2.6 * MM,
    "dz_width_deep": 0.5 * MM, "dz_width_top": 0.2 * MM, "bottom_relax_depth": 0.4 * MM,
}
SOLAR_INTERNAL_LENGTHS = {
    "seed_z_full": -0.2e8,         # initial velocity seed: full amplitude below ...
    "seed_z_zero": 0.1e8,          # ... and zero above
    "ext_step": 5.0e5,             # step of the adiabatic extension below the 1D model
}
TOP_LOG_TAU = -8.0             # automatic top of the box: log10 tau_Ross of the (isothermally extended) 1D model
SOLAR_Z_TOP_GRID = 0.55 * MM   # the solar grid the automatic dz_ratio_top keeps the surface cells of ...
SOLAR_DZ_RATIO_TOP = 2.5       # ... (top 0.55 Mm, dz_ratio_top 2.5)
MAX_DZ_TOP_HP = 0.75           # automatic top: cells at the top at most this many (surface) H_p high, else lower it
PLATEAU_MAX_HP = 2.0           # automatic fine-cell plateau above z = 0 for nz > NZ_REF: at most this many H_p
NZ_REF = 64                    # automatic dz_ratio_top for nz > NZ_REF: the surface cell keeps its size on the
                               # NZ_REF-cell grid (Sun: 15 km = 0.1 H_p; it sets the time step) and the extra cells
                               # first make the layers above z = 0 less stretched, down to uniform (ratio 1)


def z_at_log_tau(ref, g: float, log_tau: float) -> float:
    """Height [cm] where the 1D reference model reaches log10 tau_Ross = log_tau; above its top, an isothermal
    continuation with constant kappa (tau proportional to P, scale height H = (P / rho)_top / g)."""
    o = np.argsort(ref.log_tau_ross)
    lt = np.asarray(ref.log_tau_ross, dtype=np.float64)[o]
    z = np.asarray(ref.z, dtype=np.float64)[o]
    if log_tau >= lt[0]:
        return float(np.interp(log_tau, lt, z))
    k = int(np.argmax(ref.z))
    H = float(ref.P_gas[k] / ref.rho[k]) / g
    return float(ref.z[k]) + H * math.log(10.0) * (float(lt[0]) - log_tau)
# solar set-up values that scale with t_u [s]
SOLAR_TIMES = {
    "t_end": 3600.0, "png_every": 30.0,
    "radial_damping_time": 300.0, "bottom_relax_time": 60.0,
}

MAX_WIDTH_R1 = 0.5      # box width  <= 0.5 R1
MAX_DEPTH_R1 = 0.25     # box depth  <= 0.25 R1 below R1
MAX_HEIGHT_R1 = 0.25    # box height <= 0.25 R1 above R1


def log_tau_at_z(ref, g: float, z: float) -> float:
    """Inverse of z_at_log_tau: log10 tau_Ross of the (isothermally extended) 1D reference model at height z."""
    o = np.argsort(ref.z)
    zz = np.asarray(ref.z, dtype=np.float64)[o]
    lt = np.asarray(ref.log_tau_ross, dtype=np.float64)[o]
    if z <= zz[-1]:
        return float(np.interp(z, zz, lt))
    k = int(np.argmax(ref.z))
    H = float(ref.P_gas[k] / ref.rho[k]) / g
    return float(lt[-1]) - (z - float(zz[-1])) / (H * math.log(10.0))


def surface_scales(ref) -> Tuple[float, float, float]:
    """(H_p [cm], t_u [s], g [cm/s^2]) at tau_Ross = 1 (z = 0) of the 1D reference model."""
    from sphera.constants import G_GRAV, M_SUN

    g = G_GRAV * M_SUN * float(ref.mass_msun) / float(ref.R1) ** 2
    o = np.argsort(ref.z)
    p_over_rho = float(np.interp(0.0, np.asarray(ref.z)[o], (np.asarray(ref.P_gas) / np.asarray(ref.rho))[o]))
    return p_over_rho / g, math.sqrt(p_over_rho) / g, g


def convection_speed_ratio(ref) -> float:
    """(sigma Teff^4 / rho)^(1/3) / sqrt(P / rho) at tau_Ross = 1 relative to the Sun: how fast the convection is
    compared with the sound speed (1 = Sun, giants above, ~0.17 for a 3000 K, log g 5.5 dwarf)."""
    o = np.argsort(ref.z)
    z = np.asarray(ref.z, dtype=np.float64)[o]
    rho, P = (float(np.interp(0.0, z, np.asarray(a, dtype=np.float64)[o])) for a in (ref.rho, ref.P_gas))
    return (SIGMA_SB * float(ref.teff) ** 4 / rho) ** (1.0 / 3.0) / math.sqrt(P / rho) / V_CT_SUN_REF


def turnover_time_estimate(ref, z_ext, rho_ext, z_bottom: float) -> float:
    """Estimated convective turnover time depth / v_z,rms [s] of a box from z_bottom to the surface, for the density of
    the 1D reference model and its continuation (z_ext, rho_ext) below it."""
    z = np.concatenate([np.asarray(z_ext, dtype=np.float64), np.asarray(ref.z, dtype=np.float64)])
    r = np.concatenate([np.asarray(rho_ext, dtype=np.float64), np.asarray(ref.rho, dtype=np.float64)])
    z, i = np.unique(z, return_index=True)
    rq = np.exp(np.interp(np.linspace(z_bottom, 0.0, 2001), z, np.log(r[i])))
    v = math.sqrt(float(np.mean((SIGMA_SB * float(ref.teff) ** 4 / rq) ** (2.0 / 3.0))))
    return -float(z_bottom) / (V_CONV_FRACTION * v)


def convective_run_length(cfg, cfg_user, info, t_turn: float):
    """(cfg, message or None): the automatic run length, frame interval and limit of run_until_relaxed of resolve_setup
    lengthened to SUN_TURNOVERS turnovers of t_turn seconds, if they are shorter (by more than 10%, so the Sun keeps
    its 3600 s). A t_end set in RunConfig is not changed."""
    info["t_turn_est_s"] = float(t_turn)
    relax = bool(getattr(cfg, "run_until_relaxed", False))
    fr = 1.0 if relax else float(getattr(cfg, "run_time_factor", 1.0))
    f = SUN_TURNOVERS * t_turn * fr / info["t_run"]
    if (cfg_user.t_end is not None and not relax) or f <= 1.1:
        return cfg, None
    info["t_run"] *= f
    upd = {"t_end": cfg.t_end * f}
    if getattr(cfg, "n_frames", None) is not None or cfg_user.png_every is None:
        upd["png_every"] = cfg.png_every * f
    return dataclasses.replace(cfg, **upd), (
        f"Slow convection (turnover ~{t_turn:.4g} s = {t_turn / info['t_u_s']:.0f} dynamical times): automatic run length "
        f"{f:.3g} x longer, {info['t_run']:.4g} s, for as many turnovers as the Sun")


def _auto_dz_ratio_top(z_top: float, z_top_ref: float, width: float) -> float:
    """dz_ratio_top that gives the layers 0 < z < z_top the same share of the grid (integral of 1 / f) as the
    reference grid (top z_top_ref, ratio SOLAR_DZ_RATIO_TOP) - the surface cells then keep their size."""
    def share(top, r):
        z = np.linspace(0.0, max(top, 0.0), 4001)
        f = 1.0 + (r - 1.0) * np.tanh(z / width) ** 2
        return float(_trapezoid(1.0 / f, z))
    target = share(z_top_ref, SOLAR_DZ_RATIO_TOP)
    if z_top <= z_top_ref:
        return SOLAR_DZ_RATIO_TOP
    lo, hi = SOLAR_DZ_RATIO_TOP, 50.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if share(z_top, mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _stretch_integral(cfg, upd, ratio_top: float, plateau: float = 0.0) -> float:
    """Integral of 1 / f over [z_bottom, z_top] of make_z_grid's stretching function: the surface cell (f = 1) is
    this / nz."""
    zf = np.linspace(upd["z_bottom"], upd["z_top"], 20001)
    f = (1.0 + (cfg.dz_ratio_deep - 1.0) * np.tanh(np.maximum(-zf, 0.0) / upd["dz_width_deep"]) ** 2
         + (ratio_top - 1.0) * np.tanh(np.maximum(zf - plateau, 0.0) / upd["dz_width_top"]) ** 2)
    return float(np.sum(0.5 * (1.0 / f[1:] + 1.0 / f[:-1]) * np.diff(zf)))


def _bisect(fn, lo, hi, target, increasing):
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if (fn(mid) < target) == increasing:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _nz_grid_shape(cfg, upd, ratio_ref: float, Hp: float, plateau_set):
    """(dz_ratio_top, dz_plateau_top) for nz > NZ_REF: the surface cell keeps its size on the NZ_REF-cell grid
    (ratio_ref, no plateau; it sets the time step) and the extra cells are spent, in this order, on (1) a plateau
    of surface-size cells above z = 0 up to PLATEAU_MAX_HP surface H_p (the photosphere's cooling layer and the
    corrugated tau = 1 surface), at the reference stretching above it; (2) less stretching above the plateau, down
    to uniform cells (ratio 1); (3) beyond that the whole grid gets finer. nz <= NZ_REF: (ratio_ref, 0). A plateau
    set in RunConfig is kept and only the ratio is chosen."""
    zt = upd["z_top"]
    if cfg.nz <= NZ_REF or zt <= 0.0:
        return ratio_ref, (0.0 if plateau_set is None else float(plateau_set))
    target = cfg.nz * _stretch_integral(cfg, upd, ratio_ref) / NZ_REF      # = nz x the reference surface cell
    zp_max = min(PLATEAU_MAX_HP * Hp, 0.5 * zt)
    if plateau_set is None:
        if _stretch_integral(cfg, upd, ratio_ref, zp_max) >= target:      # (1) plateau only
            zp = _bisect(lambda p: _stretch_integral(cfg, upd, ratio_ref, p), 0.0, zp_max, target, True)
            return ratio_ref, zp
        zp = zp_max
    else:
        zp = float(plateau_set)
    if _stretch_integral(cfg, upd, 1.0, zp) <= target:                     # (3) uniform above, finer everywhere
        return 1.0, zp
    return _bisect(lambda r: _stretch_integral(cfg, upd, r, zp), 1.0, ratio_ref, target, False), zp   # (2)


def _top_cell(cfg, upd) -> float:
    from .config import make_z_grid
    c = dataclasses.replace(cfg, **upd)
    return float(make_z_grid(c, upd["z_top"])[1][-1])


def _limit_top_by_resolution(cfg, upd, Hp, fL, ref, g, warnings, shape) -> None:
    """Automatic top and grid: if the top cells would be higher than MAX_DZ_TOP_HP surface scale heights (too few
    vertical cells for the high log tau = TOP_LOG_TAU top, e.g. nz = 32 for the Sun), lower the top until they are
    not (at most down to the old 3.7 H_p top), with a warning. Such coarse top cells (~1 H_p) let the upper
    atmosphere collapse in the first minutes (tested: a 32^3 Sun left the tables after 140 s)."""
    lim = MAX_DZ_TOP_HP * Hp
    if _top_cell(cfg, upd) <= lim:            # the final grid (shape(): incl. the nz > NZ_REF shaping)
        return
    z_hi, lt_hi = upd["z_top"], log_tau_at_z(ref, g, upd["z_top"])
    lo, hi = SOLAR_Z_TOP_GRID * fL, upd["z_top"]
    if hi <= lo:
        # the top is already at or below the old 3.7 H_p top (e.g. limited by the curvature): lowering it further
        # is not this function's job, and bisecting [lo, hi] would raise it (until 2026-12-21)
        warnings.append(f"WARNING: nz = {cfg.nz}: the top cells are more than {MAX_DZ_TOP_HP:g} H_p high, and the box "
                        f"top (z = {hi / Hp:.1f} H_p) is not lowered further; use more vertical cells.")
        return

    w_top = SOLAR_LENGTHS["dz_width_top"] * fL if cfg.dz_width_top is None else float(cfg.dz_width_top)

    def set_top(zt):
        upd["z_top"] = zt
        upd["dz_width_top"] = min(w_top, 0.5 * zt)
        shape()

    set_top(lo)
    if _top_cell(cfg, upd) <= lim:
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            set_top(mid)
            if _top_cell(cfg, upd) <= lim:
                lo = mid
            else:
                hi = mid
        set_top(lo)
    warnings.append(
        f"WARNING: nz = {cfg.nz} is too coarse for the automatic box top at log tau_Ross = {lt_hi:.1f} "
        f"(z = {z_hi / Hp:.1f} H_p: its top cells would be more than {MAX_DZ_TOP_HP:g} H_p high, and the upper "
        f"atmosphere collapses). The top was lowered to z = {upd['z_top'] / Hp:.1f} H_p (log tau_Ross ~ "
        f"{log_tau_at_z(ref, g, upd['z_top']):.1f} of the 1D model), so the 3D model reaches less high and the 1D "
        f"files of its average take the upper layers from the 1D model. nz >= 48 keeps the full top.")


def resolve_setup(cfg, ref):
    """Return (cfg_resolved, info): every None length/time of ``cfg`` replaced by its scaled solar value, z_top
    limited to the 1D model, curvature limits applied. ``info`` holds the scale factors, internal lengths and
    warnings."""
    Hp, tu, g = surface_scales(ref)
    fL = Hp / HP_SUN_REF
    ft = tu / TU_SUN_REF
    R1 = float(ref.R1)
    upd: Dict[str, float] = {}
    auto = []
    for k, v in SOLAR_LENGTHS.items():
        if getattr(cfg, k) is None:
            upd[k] = v * fL
            auto.append(k)
        else:
            upd[k] = float(getattr(cfg, k))
    relax = bool(getattr(cfg, "run_until_relaxed", False))
    for k, v in SOLAR_TIMES.items():
        if getattr(cfg, k) is None or (relax and k == "t_end"):
            # run length and output intervals scale with run_time_factor (not with run_until_relaxed, which
            # ignores t_end and run_time_factor); relaxation/damping times do not
            fr = (1.0 if relax else float(getattr(cfg, "run_time_factor", 1.0))) \
                if k in ("t_end", "png_every") else 1.0
            upd[k] = v * ft * fr
            auto.append(k)
        else:
            upd[k] = float(getattr(cfg, k))
    t_run = upd["t_end"]                                  # run length (run_until_relaxed: the automatic one)
    if relax:                                             # the loop runs until relaxed, at most up to this time
        upd["t_end"] = float(cfg.relax_max_time_factor) * t_run
    if getattr(cfg, "n_frames", None) is not None:      # frames evenly spaced from t = 0 to t_end inclusive
        upd["png_every"] = t_run / (int(cfg.n_frames) - 1)
        if "png_every" in auto:
            auto.remove("png_every")
    internal = {k: v * fL for k, v in SOLAR_INTERNAL_LENGTHS.items()}
    # top of the box: by default log tau_Ross = TOP_LOG_TAU of the (isothermally extended) 1D reference model
    if cfg.z_top is None:
        upd["z_top"] = z_at_log_tau(ref, g, TOP_LOG_TAU)
        auto.append("z_top")
    else:
        upd["z_top"] = float(cfg.z_top)

    warnings = []
    capped = []
    if upd["Lx"] > MAX_WIDTH_R1 * R1 or upd["Ly"] > MAX_WIDTH_R1 * R1:
        upd["Lx"] = min(upd["Lx"], MAX_WIDTH_R1 * R1)
        upd["Ly"] = min(upd["Ly"], MAX_WIDTH_R1 * R1)
        capped.append(f"width to {MAX_WIDTH_R1:g} R1")
    if -upd["z_bottom"] > MAX_DEPTH_R1 * R1:
        upd["z_bottom"] = -MAX_DEPTH_R1 * R1
        capped.append(f"depth to {MAX_DEPTH_R1:g} R1")
    if upd["z_top"] > MAX_HEIGHT_R1 * R1:
        upd["z_top"] = MAX_HEIGHT_R1 * R1
        if cfg.z_top is not None:          # the automatic top (1D model's top) is simply limited, not a warning
            capped.append(f"height to {MAX_HEIGHT_R1:g} R1")
    # the stretched grid and the bottom layer must fit into a (possibly limited) box
    depth = -upd["z_bottom"]
    upd["dz_width_deep"] = min(upd["dz_width_deep"], 0.5 * depth)
    upd["bottom_relax_depth"] = min(upd["bottom_relax_depth"], 0.25 * depth)
    upd["dz_width_top"] = min(upd["dz_width_top"], 0.5 * upd["z_top"]) if upd["z_top"] > 0 else upd["dz_width_top"]
    if getattr(cfg, "dz_ratio_top", None) is None:
        def shape():         # the grid shape at the current top: automatic ratio, then the nz > NZ_REF shaping
            r0 = _auto_dz_ratio_top(upd["z_top"], SOLAR_Z_TOP_GRID * fL, upd["dz_width_top"])
            upd["dz_ratio_top"], upd["dz_plateau_top"] = _nz_grid_shape(cfg, upd, r0, Hp,
                                                                         getattr(cfg, "dz_plateau_top", None))
        shape()
        if cfg.z_top is None:
            # checked on the final grid: before 2026-12-21 the top cells were measured before the nz > 64 shaping,
            # which makes them finer, and the top was clipped for grids that would have resolved it
            _limit_top_by_resolution(cfg, upd, Hp, fL, ref, g, warnings, shape)
    elif getattr(cfg, "dz_plateau_top", None) is None:
        upd["dz_plateau_top"] = 0.0
    internal["seed_z_full"] = max(internal["seed_z_full"], -0.5 * depth)
    if capped:
        warnings.append(
            f"WARNING: H_p = {Hp / R1:.3f} R1: the star is too extended for a box-in-a-star model. The box was "
            f"limited ({', '.join(capped)}): it is only {upd['Lx'] / Hp:.1f} H_p wide and {depth / Hp:.1f} H_p deep "
            "(the Sun: 40 and 17 H_p), so the convection cannot develop as in a real star and the result is not "
            "reliable. model_type = 'auto' or 'star-in-box' computes a global (star-in-a-box) model instead.")
    elif ((upd["Lx"] > 0.1 * R1 or depth > 0.05 * R1)
          and getattr(cfg, "rt_geometry", "plane-parallel") != "spherical"):
        # only a hint when it can be acted on: with spherical radiative transfer the curvature is already followed
        warnings.append(
            f"Note: the box spans {100 * upd['Lx'] / R1:.0f}% of R1 horizontally and {100 * depth / R1:.0f}% in "
            "depth; gravity varies with r as in a sphere, but the plane-parallel radiative transfer neglects the "
            "curvature of the rays - consider rt_geometry = 'spherical'.")
    info = {"Hp_cm": Hp, "t_u_s": tu, "g_cgs": g, "f_L": fL, "f_t": ft, "R1_cm": R1, "auto": auto,
            "internal": internal, "warnings": warnings, "capped": bool(capped), "t_run": t_run}
    return dataclasses.replace(cfg, **upd), info


def _snap_range(default, lo_need, hi_need):
    """Extend a (lo, hi, step) table range to cover [lo_need, hi_need] on the same grid; unchanged if covered."""
    lo, hi, step = default
    if lo_need >= lo and hi_need <= hi:
        return default
    n_lo = max(0, math.ceil((lo - lo_need) / step - 1e-9))
    n_hi = max(0, math.ceil((hi_need - hi) / step - 1e-9))
    return (round(lo - n_lo * step, 10), round(hi + n_hi * step, 10), step)


def table_ranges(cfg, T, P, rho):
    """Opacity and EOS table ranges that cover the T, P, rho of the starting structure with margins for the
    convective fluctuations and for the radiative cooling of the upper atmosphere in 3D (T: -0.25/+0.15 dex,
    P: -1/+0.5 dex, rho: -1/+0.5 dex); the configured/default ranges are only ever extended, never shrunk (so the
    Sun keeps its tables)."""
    lT_lo, lT_hi = math.log10(float(np.min(T))) - 0.25, math.log10(float(np.max(T))) + 0.15
    lP_lo, lP_hi = math.log10(float(np.min(P))) - 1.0, math.log10(float(np.max(P))) + 0.5
    lr_lo, lr_hi = math.log10(float(np.min(rho))) - 1.0, math.log10(float(np.max(rho))) + 0.5
    opa_T = _snap_range(tuple(cfg.opacity_logT), lT_lo, lT_hi)
    opa_P = _snap_range(tuple(cfg.opacity_logP), lP_lo, lP_hi)
    eos_T = _snap_range((3.30, 5.00, 0.01), lT_lo, lT_hi)
    eos_P = _snap_range((-4.0, 10.5, 0.04), lP_lo, lP_hi)
    eos_r = _snap_range((-13.0, -1.0, 0.02), lr_lo, lr_hi)
    return {"opacity_logT": opa_T, "opacity_logP": opa_P,
            "eos": {"logT_range": eos_T[:2], "dlogT": eos_T[2], "logP_range": eos_P[:2], "dlogP": eos_P[2],
                    "logrho_range": eos_r[:2], "n_rho": int(round((eos_r[1] - eos_r[0]) / eos_r[2])) + 1,
                    "n_e": int(round(1200 * (eos_T[1] - eos_T[0]) / 1.70)) + 1},
            "planck_logT": (min(3.0, round(lT_lo - 0.05, 3)), max(5.3, round(lT_hi + 0.05, 3)))}


# ---------------------------------------------------------------- star-in-a-box (global) model
GLOBAL_T_END_TDYN = 40.0        # automatic run time [dynamical times t_dyn = sqrt(R1^3 / G M)]
GLOBAL_PNG_TDYN = 1.0 / 3.0     # only if n_frames is None


def choose_model_type(cfg, info) -> str:
    """'box-in-star' or 'star-in-box' for cfg.model_type ('auto': star-in-box when the box-in-star set-up had to be
    limited by the curvature of the star, i.e. the star is too extended for a box at its surface)."""
    if cfg.model_type != "auto":
        return cfg.model_type
    return "star-in-box" if info["capped"] else "box-in-star"


def resolve_global(cfg, ref):
    """(cfg_resolved, info) of a star-in-a-box model: grid nx^3 over a cube of side 2 global_box_half_width R1;
    None times replaced by multiples of the dynamical time t_dyn = sqrt(R1^3 / G M)."""
    from sphera.constants import G_GRAV, M_SUN

    if not (cfg.nx == cfg.ny == cfg.nz):
        raise ValueError(f"the star-in-a-box model needs a cubic grid (nx = ny = nz); got {cfg.nx}x{cfg.ny}x{cfg.nz}")
    Hp, tu, g = surface_scales(ref)
    R1 = float(ref.R1)
    GM = G_GRAV * M_SUN * float(ref.mass_msun)
    N = int(cfg.nx)
    half = float(cfg.global_box_half_width) * R1
    dx = 2.0 * half / N
    t_dyn = math.sqrt(R1 ** 3 / GM)
    auto = []
    upd = {}
    relax = bool(getattr(cfg, "run_until_relaxed", False))
    fr = 1.0 if relax else float(getattr(cfg, "run_time_factor", 1.0))
    for k, f in (("t_end", GLOBAL_T_END_TDYN),):
        if getattr(cfg, k) is None or (relax and k == "t_end"):
            upd[k] = f * t_dyn * fr
            auto.append(k)
        else:
            upd[k] = float(getattr(cfg, k))
    t_run = upd["t_end"]
    if relax:
        upd["t_end"] = float(cfg.relax_max_time_factor) * t_run
    if getattr(cfg, "n_frames", None) is not None:
        upd["png_every"] = t_run / (int(cfg.n_frames) - 1)
    elif cfg.png_every is None:
        upd["png_every"] = GLOBAL_PNG_TDYN * t_dyn * fr
        auto.append("png_every")
    else:
        upd["png_every"] = float(cfg.png_every)
    warnings = []
    ignored = [k for k in ("Lx", "Ly", "z_bottom", "z_top") if getattr(cfg, k) is not None]
    if ignored:
        warnings.append(f"Note: {', '.join(ignored)} are box-in-star settings and are not used by the star-in-a-box model.")
    if dx > 1.0 * Hp:
        warnings.append(
            f"Note: one cell is {dx / Hp:.2f} H_p (surface pressure scale height): the photosphere is not resolved, as "
            f"usual in global models; raise nx (now {N}) for a sharper surface (dx = H_p needs nx = {math.ceil(2 * half / Hp)}).")
    r_top_1d = R1 + float(np.max(ref.z))
    if r_top_1d > half:
        warnings.append(f"Note: the 1D atmosphere reaches {r_top_1d / R1:.2f} R1, beyond the box faces at "
                        f"{half / R1:.2f} R1 (its outer part is cut off; raise global_box_half_width to include it).")
    info = {"Hp_cm": Hp, "t_u_s": tu, "g_cgs": g, "R1_cm": R1, "GM": GM, "N": N, "half_cm": half, "dx_cm": dx,
            "t_dyn_s": t_dyn, "auto": auto, "warnings": warnings, "t_run": t_run}
    return dataclasses.replace(cfg, **upd), info
