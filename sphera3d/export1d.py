"""1D model atmosphere (MARCS .mod and ATLAS9 .atm) from a finished 3D model: the <3D> average.

The 3D structure is averaged over surfaces of constant Rosseland optical depth (<3D>_tau, as for the Stagger and
CO5BOLD grids; Magic et al. 2013) and over the snapshots of the Teff averaging window (the second half of the run
by default):

* box in a star: tau_Ross is integrated down every vertical column from the top of the box; T, P_gas, rho,
  kappa_Ross, the height z, v_z^2 and the turbulent pressure rho v_z^2 are interpolated onto a common log tau_Ross
  grid and averaged horizontally over the columns that reach each level (the 3D range ends where half of the
  columns end: near the top, hot shock-heated columns stop at a larger tau than cool ones); the convective (enthalpy + kinetic) flux is averaged over planes of constant
  height and mapped to the mean log tau_Ross of each plane;
* star in a box: the same on surfaces of constant tau_Ross along radial rays from the edge of the box inwards. On coarse
  grids this is only indicative: at 64^3 a cell of an AGB star spans ~3 photospheric scale heights, and even the 1D
  star put on that grid gives T(tau = 1) about 1000 K too high (300 K at 128^3).

Along columns and rays ln T, ln P and ln rho are linear between the cells, and the opacity is looked up at
TAU_SUBSTEPS points per cell (opacity changes by large factors from cell to cell).

Rosseland opacities come from the opacity bins (1 / kappa_R = sum_b dB_b/dT / kappa_b / sum_b dB_b/dT), calibrated
with the 1D reference model's own Rosseland opacity as a function of the gas pressure (the bins reproduce it only
approximately in the photosphere). Where the box does not cover the standard depth grid (above its top, or below
its bottom), the 1D reference model is joined on with the ratios of the 3D average to the reference model at the
edge of the box. The 3D code has no radiation pressure: P_rad and g_rad follow the grey Eddington approximation.

The files are written by the 1D code's own writers (sphera.marcs_io, sphera.atlas9_io) from an AtmosphereModel
built here; afterwards the header lines are relabelled as a 3D average and the MARCS Pturb column is filled with
<rho v_z^2>.
"""

import glob
import math
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

SIGMA_SB = 5.670374419e-5
C_LIGHT = 2.99792458e10
G_GRAV = 6.67430e-8
M_SUN = 1.989e33


def rosseland_bins(opa, T, P):
    """Rosseland mass opacity [cm^2/g] from the binned table (host arrays of any shape)."""
    T = np.asarray(T, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    k = opa.kappa(np, T, P)
    # weights dB_b/dT of the table's interpolant (at and beyond its ends the end interval's slope); a forward
    # difference B(1.001 T) - B(T) was 0 above the Planck table, which gave a zero opacity (until 2026-12-21)
    dB = opa.dBdT(np, T, opa.planck(np, T))
    return np.sum(dB, axis=0) / np.maximum(np.sum(dB / np.maximum(k, 1e-300), axis=0), 1e-300)


def _reference_profiles(ref):
    """The 1D reference model sorted by log tau_Ross (top first), with its Rosseland mass opacity (the model's own,
    else tau |d ln tau / dz| / rho: d tau / dz of 10^lt on the log-spaced grid was 20-27% off at the ends)."""
    o = np.argsort(ref.log_tau_ross)
    lt = np.asarray(ref.log_tau_ross, dtype=np.float64)[o]
    z = np.asarray(ref.z, dtype=np.float64)[o]
    T = np.asarray(ref.T, dtype=np.float64)[o]
    P = np.asarray(ref.P_gas, dtype=np.float64)[o]
    rho = np.asarray(ref.rho, dtype=np.float64)[o]
    tau = 10.0 ** lt
    if getattr(ref, "chi_ross", None) is not None and len(ref.chi_ross) == len(lt):
        kap = np.asarray(ref.chi_ross, dtype=np.float64)[o]
    else:
        kap = tau * np.abs(np.gradient(lt * math.log(10.0), z)) / rho
    return {"lt": lt, "z": z, "T": T, "P": P, "rho": rho, "kap": kap}


def _kappa_correction(opa, refp):
    """(ln P grid, ln correction) so that the binned Rosseland opacity matches the 1D model's along its
    structure; applied as a function of ln P_gas, clamped at the ends."""
    kb = rosseland_bins(opa, refp["T"], refp["P"])
    lnc = np.log(np.maximum(refp["kap"], 1e-300) / np.maximum(kb, 1e-300))
    lnP = np.log(refp["P"])
    o = np.argsort(lnP)
    ok = np.isfinite(lnc[o])
    return lnP[o][ok], np.clip(lnc[o][ok], -3.0, 3.0)


def _kappa(opa, corr, T, P):
    return rosseland_bins(opa, T, P) * np.exp(np.interp(np.log(np.maximum(P, 1e-300)), corr[0], corr[1]))


def _snapshots(snap_dir: str, t_from: float) -> List[str]:
    """Snapshot files from t_from on, in order of time (else the last one). The order is that of the stored times:
    the names are zero-padded to 7 digits only, so later than 1e7 s (giants) they do not sort by time."""
    files = []
    for f in glob.glob(os.path.join(snap_dir, "snap_*.npz")):
        with np.load(f, allow_pickle=False) as d:
            files.append((float(d["t"]), f))
    files.sort()
    return [f for t, f in files if t >= t_from - 1e-6] or [f for _, f in files[-1:]]


TAU_SUBSTEPS = 8            # steps between two cells for tau_Ross (box); samples per cell along the rays (global)


def _interp_columns(lt_col, q_col, grid):
    """Interpolate each column (axis 0 = depth, increasing log tau) of q onto grid, held at the ends; grid: (n,) or
    (n, ncol). Returns (n, ncol)."""
    nz, nc = lt_col.shape
    grid = np.broadcast_to(np.asarray(grid, dtype=np.float64).reshape(len(grid), -1), (len(grid), nc))
    out = np.empty(grid.shape)
    for j0 in range(0, nc, 512):                             # one searchsorted per block, the columns offset apart
        lt, q, gr = (np.asarray(a[:, j0:j0 + 512], dtype=np.float64) for a in (lt_col, q_col, grid))
        off = 1.0e3 * np.arange(lt.shape[1])                 # |log tau| < 500 (floored at 1e-300)
        i = np.searchsorted((lt + off).T.ravel(), (gr + off).T.ravel(), side="right").reshape(lt.shape[1], -1).T
        i = np.clip(i - nz * np.arange(lt.shape[1]) - 1, 0, nz - 2)
        l0, l1 = np.take_along_axis(lt, i, 0), np.take_along_axis(lt, i + 1, 0)
        w = np.clip((gr - l0) / np.where(l1 > l0, l1 - l0, 1.0), 0.0, 1.0)
        out[:, j0:j0 + 512] = (1.0 - w) * np.take_along_axis(q, i, 0) + w * np.take_along_axis(q, i + 1, 0)
    return out


def _tau_and_mass(ds, kap, rho, P_top, g_top):
    """(log10 tau_Ross, ln column mass) of columns with the top first (axis 0), trapezoid over steps ds; above the
    first level an isothermal hydrostatic column: mass P / g, tau = kappa P / g."""
    kr = kap * rho
    m0 = P_top / g_top
    ds = np.reshape(ds, (-1, 1))
    tau = np.concatenate([[kap[0] * m0], 0.5 * (kr[1:] + kr[:-1]) * ds]).cumsum(axis=0)
    m = np.concatenate([[m0], 0.5 * (rho[1:] + rho[:-1]) * ds]).cumsum(axis=0)
    return np.log10(np.maximum(tau, 1e-300)), np.log(m)


def _tau_surface_means(columns, grid, dlt: float) -> Dict[str, np.ndarray]:
    """Means over surfaces of constant tau_Ross, over the columns that reach each level and then over the snapshots.
    columns: per snapshot a dict of (depth, column) arrays, top first: lt, lnm and the quantities to average (T, ...).
    T_sd is the rms of T on the surfaces (T interpolated, then squared; until 2026-12-25 T^2 was interpolated, which
    gave a horizontally uniform box a spread of up to 200 K between two cells at the steep front).
    kap is the opacity that belongs to the averaged tau and column mass, d tau / d<m> = 1 / <1 / kappa>, taken from
    the mass of every column between the edges of each level's bin, so that int kap dm gives back tau. (Until
    2026-12-25 the arithmetic mean of kappa: below the surface of giants, where kappa ~ T^10 varies by orders of
    magnitude on a tau surface, up to 8 times too large.)"""
    acc: Dict[str, np.ndarray] = {}
    for c in columns:
        lt = c["lt"]
        reach = (grid[:, None] >= lt[0][None, :]) & (grid[:, None] <= lt[-1][None, :])         # (n_grid, n_col)
        w = reach / np.maximum(reach.sum(axis=1, keepdims=True), 1)
        vals = {}
        for k, q in c.items():
            if k in ("lt", "lnm"):
                continue
            v = _interp_columns(lt, q, grid)
            vals[k] = np.sum(v * w, axis=1)
            if k == "T":
                vals["T2"] = np.sum(v * v * w, axis=1)
        e0 = np.clip(grid[:, None] - 0.5 * dlt, lt[0], lt[-1])
        e1 = np.clip(grid[:, None] + 0.5 * dlt, lt[0], lt[-1])
        dm = np.exp(_interp_columns(lt, c["lnm"], e1)) - np.exp(_interp_columns(lt, c["lnm"], e0))
        dtau = np.where(reach, 10.0 ** e1 - 10.0 ** e0, 1.0)
        vals["inv_kap"] = np.sum(dm / np.maximum(dtau, 1e-300) * w, axis=1)
        for k, v in vals.items():
            acc[k] = acc.get(k, 0.0) + v / len(columns)
    acc["kap"] = 1.0 / np.maximum(acc.pop("inv_kap"), 1e-300)
    acc["T_sd"] = np.sqrt(np.maximum(acc.pop("T2") - acc["T"] ** 2, 0.0))
    return acc


VMICRO_LOG_TAU = (-3.0, -0.5)       # log tau_Ross range of the single vmicro / vmacro values (weak to strong lines)


def _line_velocities(lt, lnm, T, v, levels) -> np.ndarray:
    """Microturbulence of one snapshot: variances of the velocity along the columns (v: vertical or radial; arrays
    (depth, column), top first), as lines formed at the given log tau_Ross levels see them. A line of constant opacity
    with optical depth 1 at the column mass m0 (the mean of ln m on the level) forms with the weight
    x exp(-x) d ln x, x = m / m0. The velocity differences within this range of one column widen the line profile
    where it absorbs, which makes strong lines stronger: microturbulence. Differences between the columns' mean
    velocities only shift the profiles (macroturbulence). Returns (levels, 4): mean T, variance within the columns,
    variance between them [cm^2/s^2], and the fraction of the columns that reach the level."""
    out = np.full((len(levels), 4), np.nan)
    dln = np.gradient(lnm, axis=0)
    m_at = _interp_columns(lt, lnm, np.asarray(levels, dtype=np.float64))
    for k, l in enumerate(levels):
        ok = (lt[0] <= l) & (lt[-1] >= l)
        out[k, 3] = ok.mean()
        if not ok.any():
            continue
        x = np.exp(np.minimum(lnm - np.mean(m_at[k][ok]), 6.0))
        w = x * np.exp(-x) * dln
        w = w / np.maximum(w.sum(axis=0), 1e-300)
        vm = np.sum(w * v, axis=0)
        out[k, :3] = np.mean(np.sum(w * T, axis=0)), np.mean(np.sum(w * (v - vm) ** 2, axis=0)), np.var(vm)
    return out


def _velocity_summary(parts) -> Dict[str, Any]:
    """Mean over the snapshots of _line_velocities, as Doppler velocities sqrt(2) sigma [km/s] (the definition of
    vmicro), at the levels that at least 90% of the columns reach in every snapshot."""
    levels, arrs = parts[0][0], np.array([p[1] for p in parts])
    use = np.all(arrs[:, :, 3] >= 0.9, axis=0)
    if not use.any():
        return {}
    a = np.mean(arrs[:, use], axis=0)
    lt = np.asarray(levels)[use]
    mic, mac = (np.sqrt(2.0 * a[:, j]) / 1e5 for j in (1, 2))
    sel = (lt >= VMICRO_LOG_TAU[0] - 1e-9) & (lt <= VMICRO_LOG_TAU[1] + 1e-9)
    if not sel.any():
        return {}
    rms = lambda q: round(float(np.sqrt(np.mean(q[sel] ** 2))), 3)                        # noqa: E731
    return {"vmicro_km_s": rms(mic), "vmacro_km_s": rms(mac),
            "log_tau_range": [float(lt[sel][0]), float(lt[sel][-1])],
            "log_tau_ross": [float(q) for q in lt], "T_K": [round(float(q), 1) for q in a[:, 0]],
            "vmicro_of_depth_km_s": [round(float(q), 3) for q in mic],
            "vmacro_of_depth_km_s": [round(float(q), 3) for q in mac]}


VEL_LEVELS = np.arange(-6.0, 1.01, 0.5)


def average_box(snap_files, opa, corr, g_of_z, dlt: float = 0.05, n_sub: int = TAU_SUBSTEPS) -> Dict[str, Any]:
    """<3D>_tau average of box-in-a-star snapshots (arrays [z, x, y], z increasing upwards). Between two cells ln T,
    ln P, ln rho and v_z are linear in z and kappa is looked up at n_sub steps, as in the radiative transfer
    (ray_tables.py): over the steep front below the surface of giants kappa changes by orders of magnitude from cell
    to cell, and the plain trapezoid put tau = 1 too high up, in gas ~60 K too cool (until 2026-12-25)."""
    columns, planes, vels = [], [], []
    for f in snap_files:
        with np.load(f, allow_pickle=False) as d:
            z = np.asarray(d["z"], dtype=np.float64)
            T, P, rho, vx, vy, vz, e = (np.asarray(d[k], dtype=np.float64)
                                        for k in ("T", "P", "rho", "vx", "vy", "vz", "e"))
        nz = len(z)
        v2c = (vx * vx + vy * vy + vz * vz).reshape(nz, -1)
        rc = rho.reshape(nz, -1)
        vc = vz.reshape(nz, -1)
        # convective flux on planes of constant z: enthalpy flux (mass-flux corrected) + kinetic energy flux
        h = (e + P / rho).reshape(nz, -1)
        mf = rc * vc
        Fc = np.mean(mf * h, axis=1) - np.mean(mf, axis=1) * np.mean(h, axis=1) + np.mean(0.5 * rc * v2c * vc, axis=1)
        # columns refined to n_sub steps per cell, top first
        n = max(int(n_sub), 1)
        x = np.arange((nz - 1) * n + 1) / n
        i = np.minimum(x.astype(np.int64), nz - 2)
        w = (x - i)[:, None]

        def fine(a):
            a = a[::-1]
            return (1.0 - w) * a[i] + w * a[i + 1]

        lnP = fine(np.log(P.reshape(nz, -1)))
        Tf = np.exp(fine(np.log(T.reshape(nz, -1))))
        rf = np.exp(fine(np.log(rc)))
        vf = fine(vc)
        zf = fine(z[:, None])
        lt, lnm = _tau_and_mass(-np.diff(zf[:, 0]), _kappa(opa, corr, Tf, np.exp(lnP)), rf, np.exp(lnP[0]),
                                float(g_of_z(z[-1])))        # tau from the top downwards: increasing log tau
        planes.append((np.mean(lt[::n], axis=1), Fc[::-1]))          # mean log tau of each z plane
        vels.append((VEL_LEVELS, _line_velocities(lt, lnm, Tf, vf, VEL_LEVELS)))
        columns.append({"lt": lt, "lnm": lnm, "T": Tf, "lnP": lnP, "rho": rf, "z": np.broadcast_to(zf, Tf.shape),
                        "P_turb": rf * vf * vf, "v2": vf * vf})
    # depth range reached by at least half of the columns; each tau level is averaged over the columns that
    # reach it (near the top hot, shock-heated columns end at a larger tau than the cool ones)
    lo = max(float(np.percentile(c["lt"][0], 50)) for c in columns)
    hi = min(float(np.percentile(c["lt"][-1], 50)) for c in columns)
    grid = np.arange(math.ceil(lo / dlt) * dlt, math.floor(hi / dlt) * dlt + 1e-9, dlt)
    m = _tau_surface_means(columns, grid, dlt)
    Fc_m = np.mean([np.interp(grid, l, F) for l, F in planes], axis=0)
    return {"lt": grid, "T": m["T"], "P": np.exp(m["lnP"]), "rho": m["rho"], "kap": m["kap"], "z": m["z"],
            "P_turb": m["P_turb"], "v_conv": np.sqrt(np.maximum(m["v2"], 0.0)), "F_conv": Fc_m,
            "n_snap": len(columns), "T_sd": m["T_sd"],        # horizontal + temporal rms of T
            "velocities": _velocity_summary(vels),
            "kind": "<3D> average over surfaces of constant tau_Ross"}


def _fibonacci_dirs(n: int) -> np.ndarray:
    """n nearly evenly spread unit vectors (Fibonacci sphere), (n, 3)."""
    i = np.arange(n) + 0.5
    mu = 1.0 - 2.0 * i / n
    phi = math.pi * (1.0 + 5.0 ** 0.5) * i
    s = np.sqrt(1.0 - mu * mu)
    return np.stack([s * np.cos(phi), s * np.sin(phi), mu], axis=1)


GLOBAL_RAYS = 512           # radial rays of the star-in-a-box average


def average_global(snap_files, opa, corr, GM_of_r, dx: float, dlt: float = 0.05, n_dir: int = GLOBAL_RAYS) -> Dict[str, Any]:
    """<3D>_tau average of star-in-a-box snapshots (arrays [x, y, z], star at the centre), as for the box in a star:
    tau_Ross integrated inwards along GLOBAL_RAYS radial rays from the inscribed sphere's edge (trilinear samples of
    ln T, ln P, ln rho and v_r every dx / TAU_SUBSTEPS, kappa looked up there), then the quantities averaged over the rays
    on surfaces of constant tau (_tau_surface_means), then over the snapshots. The convective flux is the shell average
    at the rays' mean radius of each level. (Until 2026-12-21 tau came from the shell average <kappa rho>, the mean
    over the columns' optical depths, which the dense, opaque columns dominate: tau = 1 too far out, and the
    structure on it a mean over different depths.)"""
    from scipy.ndimage import map_coordinates

    D = _fibonacci_dirs(int(n_dir))
    columns, shells, vels = [], [], []
    for f in snap_files:
        with np.load(f, allow_pickle=False) as d:
            c = np.asarray(d["x_R1"], dtype=np.float64)
            T, P, rho, vx, vy, vz, e = (np.asarray(d[k], dtype=np.float64) for k in ("T", "P", "rho", "vx", "vy", "vz", "e"))
        N = len(c)
        cc = (np.arange(N) + 0.5 - 0.5 * N) * dx                 # cm
        X, Y, Z = np.meshgrid(cc, cc, cc, indexing="ij")
        r = np.sqrt(X * X + Y * Y + Z * Z)
        vr = (vx * X + vy * Y + vz * Z) / np.maximum(r, 1e-30)
        # shells: the convective flux (as before)
        r_max = 0.5 * N * dx                                      # inscribed sphere
        dr = 0.5 * dx
        ish = np.floor(r / dr).astype(np.int64).ravel()
        nsh = int(r_max / dr)
        m = ish < nsh
        ish = ish[m]
        cnt_raw = np.bincount(ish, minlength=nsh).astype(np.float64)
        cnt = np.maximum(cnt_raw, 1.0)
        full = cnt_raw > 0

        def sh(q):
            return (np.bincount(ish, np.asarray(q).ravel()[m], minlength=nsh) / cnt)[full]

        rs = sh(r)
        h = e + P / rho
        mf = rho * vr
        Fc_sh = sh(mf * h) - sh(mf) * sh(h) + sh(0.5 * rho * (vx * vx + vy * vy + vz * vz) * vr)
        # rays: samples every dx / TAU_SUBSTEPS out to one cell inside the inscribed sphere, outermost first
        ds = dx / TAU_SUBSTEPS
        rr = np.arange(0.5 * ds, r_max - dx, ds)[::-1]
        idx = (D[:, None, :] * rr[None, :, None] / dx + 0.5 * N - 0.5).reshape(-1, 3).T

        def samp(a):
            return map_coordinates(a, idx, order=1, mode="nearest").reshape(len(D), len(rr)).T

        Ts, lnP, rhos, vs = np.exp(samp(np.log(T))), samp(np.log(P)), np.exp(samp(np.log(rho))), samp(vr)
        lt, lnm = _tau_and_mass(np.full(len(rr) - 1, ds), _kappa(opa, corr, Ts, np.exp(lnP)), rhos, np.exp(lnP[0]),
                                GM_of_r(rr[0]) / rr[0] ** 2)
        columns.append({"lt": lt, "lnm": lnm, "T": Ts, "lnP": lnP, "rho": rhos,
                        "r": np.broadcast_to(rr[:, None], Ts.shape), "P_turb": rhos * vs * vs, "v2": vs * vs})
        shells.append((rs, Fc_sh))
        vels.append((VEL_LEVELS, _line_velocities(lt, lnm, Ts, vs, VEL_LEVELS)))
    # common log tau grid: the range reached by at least half of the rays in every snapshot
    lo = max(float(np.percentile(c["lt"][0], 50)) for c in columns)
    hi = min(float(np.percentile(c["lt"][-1], 50)) for c in columns)
    grid = np.arange(math.ceil(lo / dlt) * dlt, math.floor(hi / dlt) * dlt + 1e-9, dlt)
    m = _tau_surface_means(columns, grid, dlt)
    # shell flux of every snapshot at its own mean radius of each level
    Fc_m = np.mean([np.interp(_tau_surface_means([{k: c[k] for k in ("lt", "lnm", "T", "r")}], grid, dlt)["r"], rs, F)
                    for c, (rs, F) in zip(columns, shells)], axis=0)
    return {"lt": grid, "T": m["T"], "P": np.exp(m["lnP"]), "rho": m["rho"], "kap": m["kap"], "r": m["r"],
            "P_turb": m["P_turb"], "v_conv": np.sqrt(np.maximum(m["v2"], 0.0)), "F_conv": Fc_m,
            "n_snap": len(columns), "T_sd": m["T_sd"],        # rms of T over the rays and snapshots
            "velocities": _velocity_summary(vels),
            "kind": f"<3D>_tau average over {int(n_dir)} radial rays (tau_Ross integrated inwards from the box edge)"}


def _join(lt_out, lt3, q3, lt_ref, q_ref, log=True):
    """3D profile on lt_out inside its range; outside it the reference profile scaled to meet it at the edge."""
    f3 = np.log if log else (lambda a: a)
    fi = np.exp if log else (lambda a: a)
    a3 = np.interp(lt_out, lt3, f3(q3))
    ar = np.interp(lt_out, lt_ref, f3(q_ref))
    top = lt_out < lt3[0]
    bot = lt_out > lt3[-1]
    d_top = f3(q3[0]) - np.interp(lt3[0], lt_ref, f3(q_ref))
    d_bot = f3(q3[-1]) - np.interp(lt3[-1], lt_ref, f3(q_ref))
    a = np.where(top, ar + d_top, np.where(bot, ar + d_bot, a3))
    return fi(a)


def column_mass(tau, P_hold, g_r, kap) -> np.ndarray:
    """Column mass RHOX [g/cm^2] above every level (tau increasing inwards) from hydrostatic equilibrium,
    dRHOX = dP_hold / g(r), with RHOX = P_hold / g at the first level (the gas above it in hydrostatic equilibrium at
    constant g). P_hold: the pressure that holds the gas up (P_gas + P_turb, plus P_rad - PRADK where radiation
    pressure is included); g_r: the local gravity. Where P_hold does not increase inwards (an averaged structure need
    not be exactly hydrostatic, e.g. a drop of P_turb), the step is int dtau / kappa (kappa: Rosseland opacity per
    gram) instead, so RHOX is strictly increasing."""
    tau, P_hold, g_r, kap = (np.asarray(a, dtype=np.float64) for a in (tau, P_hold, g_r, kap))
    inv_k = 1.0 / np.maximum(kap, 1.0e-300)
    m0 = P_hold[0] / g_r[0]
    if not (np.isfinite(m0) and m0 > 0.0):
        m0 = tau[0] * inv_k[0]
    dm = np.diff(P_hold) * 2.0 / (g_r[1:] + g_r[:-1])
    dm_tau = 0.5 * (inv_k[1:] + inv_k[:-1]) * np.diff(tau)
    dm = np.where(np.isfinite(dm) & (dm > 0.0), dm, dm_tau)
    return m0 + np.concatenate([[0.0], np.cumsum(dm)])


def build_model(avg, ref, refp, cfg, abund, eos_solver, teff: float, logg: float, R1: float, mass_msun: float,
                r_of_lt, alpha_mlt: Optional[float] = None, fconv_cartesian: bool = False,
                plane_parallel: bool = False):
    """AtmosphereModel (sphera.solver) of the averaged structure, on the 1D reference model's depth grid
    (extended to the MARCS range log tau_Ross = -5 ... +2 if needed)."""
    from sphera.convection_hse import ALPHA_MLT
    from sphera.solver import AtmosphereModel

    lt_ref = refp["lt"]
    lt_out = np.unique(np.concatenate([lt_ref[(lt_ref >= -6.0) & (lt_ref <= 2.5)], np.arange(-5.0, 2.0001, 0.25)]))
    T = np.maximum(_join(lt_out, avg["lt"], avg["T"], lt_ref, refp["T"]), 100.0)
    P = _join(lt_out, avg["lt"], avg["P"], lt_ref, refp["P"])
    kap = _join(lt_out, avg["lt"], avg["kap"], lt_ref, refp["kap"])
    vconv = np.interp(lt_out, avg["lt"], avg["v_conv"])
    # P_turb as its ratio to P, continued at the end values beyond the 3D range (until 2026-12-21 it dropped to 0
    # above the 3D range while v_conv was continued, and P_gas + P_turb could step)
    pturb = P * np.interp(lt_out, avg["lt"], avg["P_turb"] / avg["P"])
    tau = 10.0 ** lt_out
    r = r_of_lt(lt_out)
    states = []
    for Tk, Pk in zip(T, P):
        st = eos_solver.solve(float(Tk), float(Pk), with_thermo=True)
        if not st.converged:
            eos_solver._warm_x = eos_solver._warm_T = eos_solver._warm_P = None
            st = eos_solver.solve(float(Tk), float(Pk), with_thermo=True, x_init=None)
        states.append(st)
    rho = np.array([s.rho for s in states])
    g = 10.0 ** logg
    F = SIGMA_SB * teff ** 4
    area = (R1 / r) ** 2
    # flux dilution: F (R1 / r)^2 in spherical geometry; none with plane-parallel radiative transfer, whose flux is
    # constant with height (run.py takes the Teff from the top flux undiluted there; until 2026-12-21 the export
    # diluted F, F_conv and g_rad also for plane-parallel boxes, by up to (R1 / r_top)^2 in extended giants).
    # Gravity g(r) = g (R1 / r)^2 in either case (the box's own gravity).
    f_area = np.ones_like(area) if plane_parallel else area
    F_r = F * f_area
    F_conv = np.clip(np.interp(lt_out, avg["lt"], avg["F_conv"], left=0.0), 0.0, None)
    if fconv_cartesian:          # box in a star: the Cartesian box's F_conv is per unit area at R1 (it does not
        F_conv = F_conv * f_area  # dilute with r): the flux at r is F_conv (R1 / r)^2, as F (R1 / r)^2
    F_conv = np.minimum(F_conv, F_r)
    F_rad = F_r - F_conv
    g_rad = kap * F_rad / C_LIGHT                               # radiative flux only (was the total F)
    # grey Eddington radiation pressure, dP_rad = F_rad(r) / c dtau as g_rad: P_rad = PRADK + int F_rad / c dtau,
    # PRADK = (2/3) F_rad(r_top) / c. Until 2026-12-22 with the total flux, ~10x too large at tau = 100 in the
    # convective Sun (210 instead of ~22 dyn/cm^2); until 2026-12-21 also with the undiluted flux at R1
    pradk = 2.0 / 3.0 * F_rad[0] / C_LIGHT
    P_rad = pradk + F_rad[0] * tau[0] / C_LIGHT + np.concatenate(
        [[0.0], np.cumsum(0.5 * (F_rad[1:] + F_rad[:-1]) * np.diff(tau))]) / C_LIGHT
    # column mass from hydrostatic equilibrium with the local gravity g(r) = g (R1 / r)^2 (column_mass): the weight
    # of the gas is held by P_gas + P_turb + (P_rad - PRADK) - the radiation pressure at the surface, PRADK, pushes
    # on nothing above it (ATLAS9 has it as a separate PRADK card; the 1D code's RHOX is int dtau / kappa). Until
    # 2026-12-21 P_rad itself was used, which added PRADK / g(top) to every RHOX (+1% at log tau = -6 in a 32^3
    # Sun, more in hotter stars and supergiants), and flat steps where P_tot fell made RHOX non-increasing, which
    # the MARCS / ATLAS9 validators reject; before that (P + P_turb) / g with the surface g
    g_r = g * area
    rhox = column_mass(tau, P + pturb + (P_rad - pradk), g_r, kap)
    model = AtmosphereModel(
        teff=float(teff), logg=float(logg), mass_msun=float(mass_msun), abund=abund, vmicro_kms=float(cfg.vmicro),
        molecules=list(cfg.molecules), log_tau_ross=lt_out, tau_ross=tau, r=r, R1=float(R1), rhox=rhox, T=T,
        P_gas=P, P_e=np.array([s.P_e for s in states]), n_e=np.array([s.n_e for s in states]), rho=rho,
        chi_ross=kap, g_rad=g_rad, F_rad_mid=F_rad, F_conv_mid=F_conv, F_conv_layer=F_conv,
        v_conv_layer=vconv, v_sound=np.array([s.v_sound for s in states]), pradk=float(pradk),
        P_rad=P_rad, n_iterations=0, max_flux_err_pct=0.0, max_div_err_pct=0.0, wl_nm=np.zeros(0),
        H_surf_lam=np.zeros(0), eos_states=states, converged=True,
        alpha_mlt=float(alpha_mlt) if alpha_mlt is not None else ALPHA_MLT, plane_parallel=bool(plane_parallel))
    return model, pturb


def _relabel(marcs_path, atlas_path, label, model, pturb):
    """Mark the files as a 3D average, fill the MARCS Pturb column with <rho v_z^2> and replace its RHOX column
    (the writer's (Pg + Prad) / g_surf) by the model's hydrostatic column mass (build_model), as in the ATLAS9 file."""
    from scipy.interpolate import PchipInterpolator
    from sphera.solar_abundances import DEFAULT_SOLAR_MIXTURE
    stamp = datetime.now().strftime("%Y%m%d")
    ab = model.abund
    non_default = getattr(ab, "solar_mixture", DEFAULT_SOLAR_MIXTURE) != DEFAULT_SOLAR_MIXTURE   # as the 1D writers
    with open(marcs_path, encoding="ascii") as fh:
        lines = fh.read().split("\n")
    lines[1] = (f"{model.teff:6.0f}.      Teff [K]   SPHERA-3D {label}; yyyymmdd={stamp}"
                + (f"; solar abundances {ab.solar_label}" if non_default else ""))
    try:
        k0 = next(i for i, s in enumerate(lines) if s.startswith(" k lgTauR  lgTau5"))
        pt_of = PchipInterpolator(model.log_tau_ross, pturb)
        for i in range(k0 + 1, k0 + 57):
            s = lines[i]
            lt = float(s[3:9])
            lines[i] = s[:-12] + f"{max(float(pt_of(lt)), 0.0):12.4E}"
        k2 = next(i for i, s in enumerate(lines) if s.startswith(" k lgTauR    KappaRoss"))
        lrx_of = PchipInterpolator(model.log_tau_ross, np.log(model.rhox))      # monotonic
        for i in range(k2 + 1, k2 + 57):
            s = lines[i]
            lt = float(s[3:9])
            lines[i] = s[:-14] + f"{float(np.exp(lrx_of(lt))):14.6E}"
    except (StopIteration, ValueError, IndexError):
        pass
    with open(marcs_path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(lines))
    with open(atlas_path, encoding="ascii") as fh:
        lines = fh.read().split("\n")
    lines[1] = (f"TITLE  SPHERA-3D [M/H]={ab.m_h:+.2f} [A/M]={ab.alpha_m:+.2f} [C/M]={ab.c_m:+.2f} "
                f"[O/M]={ab.o_m:+.2f} {label}" + (f" SOL={ab.solar_label}" if non_default else ""))
    with open(atlas_path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(lines))


def write_average_files(out_dir: str, run_name: str, model, pturb, label: str) -> Dict[str, str]:
    from sphera.atlas9_io import parse_and_validate_atlas9, write_atlas9_model
    from sphera.marcs_io import parse_and_validate_marcs, write_marcs_model

    mod = os.path.join(out_dir, f"{run_name}_3d_average.mod")
    atm = os.path.join(out_dir, f"{run_name}_3d_average.atm")
    write_marcs_model(model, mod)
    write_atlas9_model(model, atm)
    _relabel(mod, atm, label, model, pturb)
    parse_and_validate_marcs(mod)
    parse_and_validate_atlas9(atm, expected_layers=len(model.T))
    return {"marcs": mod, "atlas9": atm}


def export_box(cfg, out_dir, snap_dir, ref, opa, abund, eos_solver, g_of_z, teff_3d: float,
               alpha_mlt: Optional[float] = None) -> Dict[str, Any]:
    """Average a finished box-in-a-star run and write <run>_3d_average.mod / .atm."""
    refp = _reference_profiles(ref)
    corr = _kappa_correction(opa, refp)
    files = _snapshots(snap_dir, (1.0 - cfg.teff_average_fraction) * cfg.t_end)
    avg = average_box(files, opa, corr, g_of_z)
    z0 = float(np.interp(0.0, avg["lt"], avg["z"]))               # height of <tau_Ross> = 1 in the 3D average
    R1 = float(ref.R1)

    def r_of_lt(lt):
        zr = np.interp(lt, refp["lt"], refp["z"])
        z3 = np.interp(lt, avg["lt"], avg["z"]) - z0
        top, bot = lt < avg["lt"][0], lt > avg["lt"][-1]
        z = np.where(top, zr - np.interp(avg["lt"][0], refp["lt"], refp["z"]) + avg["z"][0] - z0,
                     np.where(bot, zr - np.interp(avg["lt"][-1], refp["lt"], refp["z"]) + avg["z"][-1] - z0, z3))
        return R1 + z

    t0 = float(np.load(files[0])["t"]); t1 = float(np.load(files[-1])["t"])
    label = (f"<3D>_tau average, box in a star, {avg['n_snap']} snapshot(s) t={t0:.0f}-{t1:.0f} s, "
             f"3D log tau_R {avg['lt'][0]:+.2f}..{avg['lt'][-1]:+.2f}")
    # for the comparison plot (compare1d.py): radius and gravity of every averaged level, radius of <tau_Ross> = 1
    avg.update(r_abs=R1 + avg["z"], R_tau1=R1 + z0, g=np.asarray(g_of_z(avg["z"]), dtype=np.float64),
               t_window=(t0, t1))
    try:                                   # the plot is still drawn when the files cannot be written
        model, pturb = build_model(avg, ref, refp, cfg, abund, eos_solver, teff_3d, float(cfg.logg), R1,
                                   float(cfg.mass_msun), r_of_lt, alpha_mlt, fconv_cartesian=True,
                                   # plane-parallel RT (log g >= 4): the MARCS plane-parallel convention, as the 1D
                                   # code's own models (was always spherical until 2026-12-21)
                                   plane_parallel=getattr(cfg, "rt_geometry", "spherical") != "spherical")
        paths = write_average_files(out_dir, cfg.run_name, model, pturb, label)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "velocities_3d": avg["velocities"], "_avg": avg}
    return {**paths, "velocities_3d": avg["velocities"], "n_snapshots": avg["n_snap"],
            "log_tau_3d": [float(avg["lt"][0]), float(avg["lt"][-1])],
            "teff_K": teff_3d, "logg": float(cfg.logg), "R1_cm": R1, "_avg": avg}


def export_global(cfg, out_dir, snap_dir, ref, opa, abund, eos_solver, GM: float, GM_point: float, dx: float,
                  L_erg_s: float, alpha_mlt: Optional[float] = None) -> Dict[str, Any]:
    """Average a finished star-in-a-box run and write <run>_3d_average.mod / .atm. R = radius of
    <tau_Ross> = 1 of the average, Teff = (L / 4 pi sigma R^2)^1/4, log g = log(G M / R^2)."""
    refp = _reference_profiles(ref)
    corr = _kappa_correction(opa, refp)
    files = _snapshots(snap_dir, (1.0 - cfg.teff_average_fraction) * cfg.t_end)
    avg = average_global(files, opa, corr, lambda r: GM, dx)
    if not (avg["lt"][0] <= 0.0 <= avg["lt"][-1]):
        raise ValueError(f"the average does not reach tau_Ross = 1 inside the box (log tau "
                         f"{avg['lt'][0]:+.2f}..{avg['lt'][-1]:+.2f})")
    R = float(np.interp(0.0, avg["lt"], avg["r"]))
    teff = (L_erg_s / (4.0 * math.pi * SIGMA_SB * R * R)) ** 0.25
    logg = math.log10(GM / (R * R))

    def r_of_lt(lt):
        r3 = np.interp(lt, avg["lt"], avg["r"])
        zr = np.interp(lt, refp["lt"], refp["z"])
        top, bot = lt < avg["lt"][0], lt > avg["lt"][-1]
        return np.where(top, avg["r"][0] + zr - np.interp(avg["lt"][0], refp["lt"], refp["z"]),
                        np.where(bot, avg["r"][-1] + zr - np.interp(avg["lt"][-1], refp["lt"], refp["z"]), r3))

    t0 = float(np.load(files[0])["t"]); t1 = float(np.load(files[-1])["t"])
    label = (f"<3D>_tau average, star in a box, {avg['n_snap']} snapshot(s) t={t0 / 86400:.0f}-{t1 / 86400:.0f} d, "
             f"3D log tau_R {avg['lt'][0]:+.2f}..{avg['lt'][-1]:+.2f}")
    avg.update(r_abs=avg["r"], R_tau1=R, g=GM / avg["r"] ** 2, t_window=(t0, t1))   # for compare1d.py
    try:                                   # the plot is still drawn when the files cannot be written
        model, pturb = build_model(avg, ref, refp, cfg, abund, eos_solver, teff, logg, R, float(cfg.mass_msun),
                                   r_of_lt, alpha_mlt)
        paths = write_average_files(out_dir, cfg.run_name, model, pturb, label)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "velocities_3d": avg["velocities"], "_avg": avg}
    return {**paths, "velocities_3d": avg["velocities"], "n_snapshots": avg["n_snap"],
            "log_tau_3d": [float(avg["lt"][0]), float(avg["lt"][-1])],
            "teff_K": teff, "logg": logg, "R_cm": R, "_avg": avg}
